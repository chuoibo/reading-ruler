# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ..callbacks import (
    CoordEmbeddingGradMaskCallback,
    CoordRowSmoothCallback,
    LoraWarmupFreezeCallback,
    SaveProcessorCallback,
)
from ..fp8_utils import configure_fp8_environment, patch_accelerator_for_fp8, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments, TrainingArguments


logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        ref_model: Optional["torch.nn.Module"] = None,
        **kwargs,
    ) -> None:
        kwargs["processing_class"] = kwargs.pop("tokenizer")
        # Configure FP8 environment if enabled
        training_args: TrainingArguments = kwargs.get("args")
        if training_args.fp8:
            configure_fp8_environment(training_args)
            if getattr(training_args, "fp8_backend", "auto") == "te":
                patch_accelerator_for_fp8()

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        self.ref_model = ref_model

        if ref_model is not None:
            from trl.models.utils import prepare_deepspeed, prepare_fsdp

            if getattr(self.accelerator.state, "deepspeed_plugin", None) is not None:
                if not (
                    getattr(ref_model, "is_loaded_in_8bit", False) or getattr(ref_model, "is_loaded_in_4bit", False)
                ):  # quantized models are already set on the correct device
                    self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            elif getattr(self.accelerator.state, "fsdp_plugin", None) is not None:
                if self.accelerator.is_fsdp2:
                    from accelerate.utils.fsdp_utils import fsdp2_prepare_model

                    self.ref_model = fsdp2_prepare_model(self.accelerator, self.ref_model)
                else:
                    self.ref_model = prepare_fsdp(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
                self.ref_model.eval()

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        elif finetuning_args.use_eaft_loss:
            from ..trainer_utils import eaft_loss_func

            self.compute_loss_func = lambda outputs, labels, num_items_in_batch=None: eaft_loss_func(
                outputs, labels, num_items_in_batch, finetuning_args.eaft_alpha
            )
        elif finetuning_args.use_asft_loss:
            from ..trainer_utils import asft_loss_func

            self.compute_loss_func = partial(
                asft_loss_func,
                asft_alpha=finetuning_args.asft_alpha,
            )
        elif finetuning_args.use_ntl_loss:
            from ..trainer_utils import ntl_loss_func

            tok = getattr(self.processing_class, "tokenizer", self.processing_class)
            prefix = finetuning_args.ntl_coord_token_prefix
            coord_lo = tok.convert_tokens_to_ids(f"{prefix}0>")
            coord_hi = tok.convert_tokens_to_ids(f"{prefix}1000>")
            unk = tok.unk_token_id
            no_block = coord_lo in (None, unk) or coord_hi in (None, unk) or (coord_hi - coord_lo) != 1000
            if no_block and os.environ.get("CE_ONLY_NO_COORD_BLOCK") == "1":
                # Digit-string configurations (2026-12-01): run plain CE through the SAME loss function
                # (same normalisation, same supervised-tail / fp32-only-where-supervised memory path) as the
                # token arms, so arms A and B differ only in the targets. No coord block -> NTL term is identically 0.
                if finetuning_args.ntl_loss_weight != 0.0:
                    raise ValueError("CE_ONLY_NO_COORD_BLOCK requires ntl_loss_weight: 0.")
                coord_lo = coord_hi = -1
                logger.warning_rank0("CE_ONLY_NO_COORD_BLOCK=1: no coord block; ntl_loss_func runs as plain CE.")
            elif no_block:
                raise ValueError(
                    f"use_ntl_loss requires a contiguous coordinate token block {prefix}0>..{prefix}1000>; "
                    f"resolved lo={coord_lo}, hi={coord_hi}. Add them via new_special_tokens_config first."
                )
            if coord_lo >= 0 and tok.convert_tokens_to_ids(f"{prefix}500>") != coord_lo + 500:
                raise ValueError("Coordinate tokens are not contiguous/ordered; NTL value mapping would be wrong.")

            coord_annot = None
            if finetuning_args.coord_annot_file:
                import json as _json

                with open(finetuning_args.coord_annot_file) as _f:
                    coord_annot = _json.load(_f)
                if coord_lo < 0:
                    raise ValueError("coord_annot_file needs the coordinate token block.")
                logger.info_rank0(
                    f"Annotator-aware targets: {len(coord_annot)} records from {finetuning_args.coord_annot_file}; "
                    f"sigma0={finetuning_args.coord_annot_sigma0} kappa={finetuning_args.coord_annot_kappa} "
                    f"max={finetuning_args.coord_annot_sigma_max} beta={finetuning_args.coord_annot_beta} "
                    f"points={finetuning_args.coord_annot_point_sigma}"
                )
            digit_kw = {}
            if finetuning_args.digit_soft_sigma > 0:
                if coord_lo >= 0 and not finetuning_args.digit_soft_with_coord:
                    raise ValueError("digit_soft_sigma is the digit-arm control: it needs CE_ONLY_NO_COORD_BLOCK=1 "
                                     "(or digit_soft_with_coord: true for a Dual run).")
                digit_ids = [tok.convert_tokens_to_ids(str(k)) for k in range(10)]
                if any(tok.decode([t]) != str(k) for k, t in enumerate(digit_ids)):
                    raise ValueError("digit_soft_sigma needs one token per digit.")
                digit_kw = dict(
                    digit_soft_sigma=finetuning_args.digit_soft_sigma,
                    digit_ids=digit_ids,
                    digit_key_ids=tok('bbox_1000": [', add_special_tokens=False)["input_ids"],
                    digit_skip_prev_id=tok.convert_tokens_to_ids("_"),
                )
                logger.info_rank0(f"Digit soft targets: sigma={finetuning_args.digit_soft_sigma} {digit_kw}")
            if finetuning_args.coord_read_digits:
                if coord_lo < 0 or finetuning_args.digit_soft_sigma > 0:
                    raise ValueError("coord_read_digits needs the coordinate block and excludes digit_soft_sigma.")
                digit_ids = [tok.convert_tokens_to_ids(str(k)) for k in range(10)]
                if any(tok.decode([t]) != str(k) for k, t in enumerate(digit_ids)):
                    raise ValueError("coord_read_digits needs one token per digit.")
                digit_kw = dict(
                    coord_read_digits=True,
                    digit_ids=digit_ids,
                    digit_key_ids=tok('bbox_1000": [', add_special_tokens=False)["input_ids"],
                    digit_skip_prev_id=tok.convert_tokens_to_ids("_"),
                )
                logger.info_rank0(f"Ruler head on a digit reader: {digit_kw}")
            self.compute_loss_func = partial(
                ntl_loss_func,
                ntl_weight=finetuning_args.ntl_loss_weight,
                coord_lo=coord_lo,
                coord_hi=coord_hi,
                coord_soft_sigma=finetuning_args.coord_soft_sigma,
                coord_soft_frame=finetuning_args.coord_soft_frame,
                coord_soft_shape=finetuning_args.coord_soft_shape,
                coord_ce_block_only=finetuning_args.coord_ce_block_only,
                coord_text_mask=finetuning_args.coord_text_mask,
                ntl_target_sigma=finetuning_args.ntl_target_sigma,
                ntl_rps=finetuning_args.ntl_rps,
                ntl_rps_box_only=finetuning_args.ntl_rps_box_only,
                ntl_box_rign_weight=finetuning_args.ntl_box_rign_weight,
                ntl_x1_window_weight=finetuning_args.ntl_x1_window_weight,
                ntl_scale_ref=finetuning_args.ntl_scale_ref,
                ntl_eiou_weight=finetuning_args.ntl_eiou_weight,
                coord_noise_sigma=finetuning_args.coord_noise_sigma,
                ntl_pyramid=finetuning_args.ntl_pyramid,
                coord_grid_weight=finetuning_args.coord_grid_weight,
                coord_grid_step=finetuning_args.coord_grid_step,
                coord_grid_box_only=finetuning_args.coord_grid_box_only,
                coord_annot=coord_annot,
                coord_annot_sigma0=finetuning_args.coord_annot_sigma0,
                coord_annot_kappa=finetuning_args.coord_annot_kappa,
                coord_annot_sigma_max=finetuning_args.coord_annot_sigma_max,
                coord_annot_beta=finetuning_args.coord_annot_beta,
                coord_annot_point_sigma=finetuning_args.coord_annot_point_sigma,
                **digit_kw,
            )
            logger.info_rank0(
                f"NTL loss enabled: coord token ids [{coord_lo}, {coord_hi}], weight {finetuning_args.ntl_loss_weight}."
                " Watch box_IoU in the [IoU] log line."
            )

        self.round12_views = None
        self.round12_future_edges = None
        if finetuning_args.coord_box_mtp_weight or finetuning_args.coord_view_kl_weight:
            from ..round12_views import Round12Training

            if not finetuning_args.use_ntl_loss or getattr(self.compute_loss_func, "keywords", {}).get("coord_lo", -1) < 0:
                raise ValueError("Round 12 needs the ruler CE/NTL loss on 1001 coordinate tokens.")
            self.round12_views = Round12Training(self, tok, coord_lo)
            self.round12_future_edges = self.round12_views.future

        if finetuning_args.lora_freeze_steps > 0:
            self.add_callback(LoraWarmupFreezeCallback(finetuning_args.lora_freeze_steps))

        if finetuning_args.coord_row_smooth_sigma > 0:
            self.add_callback(CoordRowSmoothCallback(finetuning_args.coord_row_smooth_sigma))
            logger.info_rank0(f"Kernel-tied coordinate rows: sigma {finetuning_args.coord_row_smooth_sigma} bins.")

        if finetuning_args.train_only_new_token_embeddings:
            tok = getattr(self.processing_class, "tokenizer", self.processing_class)
            prefix = finetuning_args.ntl_coord_token_prefix
            lo = tok.convert_tokens_to_ids(f"{prefix}0>")
            hi = tok.convert_tokens_to_ids(f"{prefix}1000>")
            unk = tok.unk_token_id
            if lo in (None, unk) or hi in (None, unk) or (hi - lo) != 1000:
                raise ValueError(
                    f"train_only_new_token_embeddings requires the {prefix}0>..{prefix}1000> block; resolved lo={lo}, hi={hi}."
                )
            self.add_callback(CoordEmbeddingGradMaskCallback(lo, hi))
            logger.info_rank0(f"Embedding grad-mask enabled: only rows [{lo}, {hi}] will train.")

        self.coord_reader = None
        if finetuning_args.coord_fourier_reader:
            from ..coord_reader import CoordFourierReader, embed_dim_device

            tok = getattr(self.processing_class, "tokenizer", self.processing_class)
            prefix = finetuning_args.ntl_coord_token_prefix
            lo, hi = tok.convert_tokens_to_ids(f"{prefix}0>"), tok.convert_tokens_to_ids(f"{prefix}1000>")
            if lo in (None, tok.unk_token_id) or hi in (None, tok.unk_token_id) or (hi - lo) != 1000:
                raise ValueError(f"coord_fourier_reader needs the {prefix}0>..{prefix}1000> block; got {lo}..{hi}.")
            hidden, device = embed_dim_device(self.model.get_input_embeddings())
            reader = CoordFourierReader(hidden, lo, hi, finetuning_args.coord_reader_scale)
            reader.to(device)
            self.model.add_module("coord_reader", reader)  # a submodule: its weight joins the optimizer
            self.coord_reader = reader.attach(self.model)
            logger.info_rank0(
                f"Coordinate value reader: {reader.phi.size(1)} Fourier features -> {hidden}, "
                f"scale {reader.scale}, zero-initialised; ids [{lo}, {hi}]."
            )

        self.coord_out_head = None
        if finetuning_args.coord_fourier_out_head:
            from ..coord_reader import CoordFourierOutHead, embed_dim_device

            tok = getattr(self.processing_class, "tokenizer", self.processing_class)
            prefix = finetuning_args.ntl_coord_token_prefix
            lo, hi = tok.convert_tokens_to_ids(f"{prefix}0>"), tok.convert_tokens_to_ids(f"{prefix}1000>")
            if lo in (None, tok.unk_token_id) or hi in (None, tok.unk_token_id) or (hi - lo) != 1000:
                raise ValueError(f"coord_fourier_out_head needs the {prefix}0>..{prefix}1000> block; got {lo}..{hi}.")
            hidden, device = embed_dim_device(self.model.get_input_embeddings())
            head = CoordFourierOutHead(hidden, lo, hi, finetuning_args.coord_out_head_scale)
            head.to(device)
            self.model.add_module("coord_out_head", head)  # a submodule: its weight joins the optimizer
            self.coord_out_head = head.attach(self.model)
            logger.info_rank0(
                f"Coordinate output head: {head.phi.size(1)} Fourier features from h ({hidden}), "
                f"scale {head.scale}, zero-initialised; logits [{lo}, {hi}]."
            )

        self.coord_nested_head = None
        if finetuning_args.coord_nested_head:
            from ..coord_reader import CoordNestedOutHead, embed_dim_device

            tok = getattr(self.processing_class, "tokenizer", self.processing_class)
            prefix = finetuning_args.ntl_coord_token_prefix
            lo, hi = tok.convert_tokens_to_ids(f"{prefix}0>"), tok.convert_tokens_to_ids(f"{prefix}1000>")
            if lo in (None, tok.unk_token_id) or hi in (None, tok.unk_token_id) or (hi - lo) != 1000:
                raise ValueError(f"coord_nested_head needs the {prefix}0>..{prefix}1000> block; got {lo}..{hi}.")
            hidden, device = embed_dim_device(self.model.get_input_embeddings())
            nh = CoordNestedOutHead(hidden, lo, hi, finetuning_args.coord_nested_rank, finetuning_args.coord_nested_scale)
            nh.to(device)
            self.model.add_module("coord_nested_head", nh)  # a submodule: its weights join the optimizer
            self.coord_nested_head = nh.attach(self.model)
            logger.info_rank0(
                f"Coordinate nested head: {nh.n_coarse} coarse bins x 10, rank {nh.rank}, scale {nh.scale}, "
                f"w zero-initialised; logits [{lo}, {hi}]."
            )

        if training_args.fp8 and hasattr(self, "accelerator"):  # verify FP8 status after trainer initialization
            verify_fp8_status(self.accelerator, training_args)

    @override
    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        super()._save(output_dir, state_dict)
        for name in ("coord_reader", "coord_out_head", "coord_nested_head", "round12_future_edges"):
            if getattr(self, name, None) is not None:
                getattr(self, name).save(output_dir if output_dir is not None else self.args.output_dir)

    @override
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model)
        for name in ("coord_reader", "coord_out_head", "coord_nested_head", "round12_future_edges"):
            part = getattr(self, name, None)
            if part is None:
                continue
            path = os.path.join(resume_from_checkpoint, part.file_name)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"resuming a run with {name} needs {path}")
            part.load_weights(path)
            logger.info_rank0(f"{name} restored from {path}.")

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(self, model, inputs, *args, **kwargs):
        if self.finetuning_args.use_asft_loss:
            with torch.no_grad():
                ref_outputs = self.ref_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask", None),
                )
                ref_logits = ref_outputs.logits
            outputs = model(**inputs)
            return self.compute_loss_func(outputs, inputs["labels"], ref_logits)
        else:
            # Memory (2026-11-30): with NTL, only the supervised tail needs logits. Pass logits_to_keep = length of
            # the tail that contains every supervised label, so the model does not materialise [T, V] logits for
            # ~6k image tokens (OOM on 24 GB). ntl_loss_func aligns labels to the kept tail; loss value unchanged.
            if self.finetuning_args.use_ntl_loss and "labels" in inputs and model.training:
                lab = inputs["labels"]
                sup = (lab != IGNORE_INDEX).any(0).nonzero()
                if len(sup):
                    first = int(sup[0])
                    keep = lab.size(1) - first + 1
                    if keep < lab.size(1):
                        inputs = {**inputs, "logits_to_keep": keep}
            if self.round12_views is not None:
                return self.round12_views.compute(super().compute_loss, model, inputs, *args, **kwargs)
            return super().compute_loss(model, inputs, *args, **kwargs)

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        input_ids_column = dataset["input_ids"]
        try:
            input_ids_list = input_ids_column.to_pylist()
        except AttributeError:
            input_ids_list = list(input_ids_column)

        decoded_inputs = self.processing_class.batch_decode(input_ids_list, skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
