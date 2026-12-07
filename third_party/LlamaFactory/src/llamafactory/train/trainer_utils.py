# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the original GaLore's implementation: https://github.com/jiaweizzhao/GaLore
# and the original LoRA+'s implementation: https://github.com/nikhil-ghosh-berkeley/loraplus
# and the original BAdam's implementation: https://github.com/Ledzy/BAdam
# and the HuggingFace's TRL library: https://github.com/huggingface/trl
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
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Optional, Union

import torch
import torch.nn.functional as F
from transformers import Trainer
from transformers.integrations import is_deepspeed_zero3_enabled
from transformers.modeling_utils import is_fsdp_enabled
from transformers.optimization import get_scheduler
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names
from typing_extensions import override

from ..extras import logging
from ..extras.constants import IGNORE_INDEX, SWANLAB_CONFIG
from ..extras.misc import get_device_name
from ..extras.packages import is_apollo_available, is_galore_available, is_ray_available
from ..hparams import FinetuningArguments, ModelArguments
from ..model import find_all_linear_modules, load_model, load_tokenizer, load_valuehead_params


if is_galore_available():
    from galore_torch import GaLoreAdafactor, GaLoreAdamW, GaLoreAdamW8bit  # type: ignore


if is_apollo_available():
    from apollo_torch import APOLLOAdamW  # type: ignore


if is_ray_available():
    import ray
    from ray.util.placement_group import PlacementGroup, placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    from ray.util.state import list_nodes


if TYPE_CHECKING:
    from transformers import PreTrainedModel, TrainerCallback, TrainerState
    from trl import AutoModelForCausalLMWithValueHead

    from ..hparams import DataArguments, TrainingArguments


logger = logging.get_logger(__name__)


class DummyOptimizer(torch.optim.Optimizer):
    r"""A dummy optimizer used for the GaLore or APOLLO algorithm."""

    def __init__(
        self, lr: float = 1e-3, optimizer_dict: Optional[dict["torch.nn.Parameter", "torch.optim.Optimizer"]] = None
    ) -> None:
        dummy_tensor = torch.randn(1, 1)
        self.optimizer_dict = optimizer_dict
        super().__init__([dummy_tensor], {"lr": lr})

    @override
    def zero_grad(self, set_to_none: bool = True) -> None:
        pass

    @override
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        pass


def create_modelcard_and_push(
    trainer: "Trainer",
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "TrainingArguments",
    finetuning_args: "FinetuningArguments",
) -> None:
    kwargs = {
        "tasks": "text-generation",
        "finetuned_from": model_args.model_name_or_path,
        "tags": ["llama-factory", finetuning_args.finetuning_type],
    }
    if data_args.dataset is not None:
        kwargs["dataset"] = data_args.dataset

    if model_args.use_unsloth:
        kwargs["tags"] = kwargs["tags"] + ["unsloth"]

    if model_args.use_kt:
        kwargs["tags"] = kwargs["tags"] + ["kt-kernel"]

    if not training_args.do_train:
        pass
    elif training_args.push_to_hub:
        trainer.push_to_hub(**kwargs)
    else:
        Trainer.create_model_card(trainer, license="other", **kwargs)  # prevent from connecting to hub


def create_ref_model(
    model_args: "ModelArguments", finetuning_args: "FinetuningArguments", add_valuehead: bool = False
) -> Optional[Union["PreTrainedModel", "AutoModelForCausalLMWithValueHead"]]:
    r"""Create reference model for PPO/DPO training. Evaluation mode is not supported.

    The valuehead parameter is randomly initialized since it is useless for PPO training.
    """
    if finetuning_args.ref_model is not None:
        ref_model_args = ModelArguments.copyfrom(
            model_args,
            model_name_or_path=finetuning_args.ref_model,
            adapter_name_or_path=finetuning_args.ref_model_adapters,
            quantization_bit=finetuning_args.ref_model_quantization_bit,
        )
        ref_finetuning_args = FinetuningArguments()
        tokenizer = load_tokenizer(ref_model_args)["tokenizer"]
        ref_model = load_model(
            tokenizer, ref_model_args, ref_finetuning_args, is_trainable=False, add_valuehead=add_valuehead
        )
        logger.info_rank0(f"Created reference model from {finetuning_args.ref_model}")
    else:
        if finetuning_args.finetuning_type == "lora":
            ref_model = None
        else:
            ref_model_args = ModelArguments.copyfrom(model_args)
            ref_finetuning_args = FinetuningArguments()
            tokenizer = load_tokenizer(ref_model_args)["tokenizer"]
            ref_model = load_model(
                tokenizer, ref_model_args, ref_finetuning_args, is_trainable=False, add_valuehead=add_valuehead
            )
            logger.info_rank0("Created reference model from the model itself.")

    return ref_model


def create_reward_model(
    model: "AutoModelForCausalLMWithValueHead", model_args: "ModelArguments", finetuning_args: "FinetuningArguments"
) -> Optional["AutoModelForCausalLMWithValueHead"]:
    r"""Create reward model for PPO training."""
    if finetuning_args.reward_model_type == "api":
        assert finetuning_args.reward_model.startswith("http"), "Please provide full url."
        logger.info_rank0(f"Use reward server {finetuning_args.reward_model}")
        return finetuning_args.reward_model
    elif finetuning_args.reward_model_type == "lora":
        model.pretrained_model.load_adapter(finetuning_args.reward_model, "reward")
        for name, param in model.named_parameters():  # https://github.com/huggingface/peft/issues/1090
            if "default" in name:
                param.data = param.data.to(torch.float32)  # trainable params should in fp32
        vhead_params = load_valuehead_params(finetuning_args.reward_model, model_args)
        assert vhead_params is not None, "Reward model is not correctly loaded."
        model.register_buffer("reward_head_weight", vhead_params["v_head.summary.weight"], persistent=False)
        model.register_buffer("reward_head_bias", vhead_params["v_head.summary.bias"], persistent=False)
        model.register_buffer(
            "default_head_weight", torch.zeros_like(vhead_params["v_head.summary.weight"]), persistent=False
        )
        model.register_buffer(
            "default_head_bias", torch.zeros_like(vhead_params["v_head.summary.bias"]), persistent=False
        )
        logger.info_rank0(f"Loaded adapter weights of reward model from {finetuning_args.reward_model}")
        return None
    else:
        reward_model_args = ModelArguments.copyfrom(
            model_args,
            model_name_or_path=finetuning_args.reward_model,
            adapter_name_or_path=finetuning_args.reward_model_adapters,
            quantization_bit=finetuning_args.reward_model_quantization_bit,
        )
        reward_finetuning_args = FinetuningArguments()
        tokenizer = load_tokenizer(reward_model_args)["tokenizer"]
        reward_model = load_model(
            tokenizer, reward_model_args, reward_finetuning_args, is_trainable=False, add_valuehead=True
        )
        logger.info_rank0(f"Loaded full weights of reward model from {finetuning_args.reward_model}")
        logger.warning_rank0("Please ensure the ppo model and reward model share SAME tokenizer and vocabulary.")
        return reward_model


def _get_decay_parameter_names(model: "PreTrainedModel") -> list[str]:
    r"""Return a list of names of parameters with weight decay. (weights in non-layernorm layers)."""
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    return decay_parameters


def _create_galore_optimizer(
    model: "PreTrainedModel",
    training_args: "TrainingArguments",
    finetuning_args: "FinetuningArguments",
) -> "torch.optim.Optimizer":
    if len(finetuning_args.galore_target) == 1 and finetuning_args.galore_target[0] == "all":
        galore_targets = find_all_linear_modules(model, finetuning_args.freeze_vision_tower)
    else:
        galore_targets = finetuning_args.galore_target

    galore_params: list[torch.nn.Parameter] = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and any(target in name for target in galore_targets):
            for param in module.parameters():
                if param.requires_grad and len(param.shape) > 1:
                    galore_params.append(param)

    galore_kwargs = {
        "rank": finetuning_args.galore_rank,
        "update_proj_gap": finetuning_args.galore_update_interval,
        "scale": finetuning_args.galore_scale,
        "proj_type": finetuning_args.galore_proj_type,
    }

    id_galore_params = {id(param) for param in galore_params}
    decay_params, nodecay_params = [], []  # they are non-galore parameters
    trainable_params: list[torch.nn.Parameter] = []  # galore_params + decay_params + nodecay_params
    decay_param_names = _get_decay_parameter_names(model)
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params.append(param)
            if id(param) not in id_galore_params:
                if name in decay_param_names:
                    decay_params.append(param)
                else:
                    nodecay_params.append(param)

    _, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(training_args)

    if training_args.optim == "adamw_torch":
        optim_class = GaLoreAdamW
    elif training_args.optim in ["adamw_bnb_8bit", "adamw_8bit", "paged_adamw_8bit"]:
        optim_class = GaLoreAdamW8bit
    elif training_args.optim == "adafactor":
        optim_class = GaLoreAdafactor
    else:
        raise NotImplementedError(f"Unknown optim: {training_args.optim}.")

    if finetuning_args.galore_layerwise:
        logger.warning_rank0("The displayed gradient norm will be all zeros in layerwise GaLore.")
        if training_args.gradient_accumulation_steps != 1:
            raise ValueError("Per-layer GaLore does not support gradient accumulation.")

        optimizer_dict: dict[torch.Tensor, torch.optim.Optimizer] = {}
        for param in nodecay_params:
            param_groups = [dict(params=[param], weight_decay=0.0)]
            optimizer_dict[param] = optim_class(param_groups, **optim_kwargs)
        for param in decay_params:
            param_groups = [dict(params=[param], weight_decay=training_args.weight_decay)]
            optimizer_dict[param] = optim_class(param_groups, **optim_kwargs)
        for param in galore_params:  # galore params have weight decay
            param_groups = [dict(params=[param], weight_decay=training_args.weight_decay, **galore_kwargs)]
            optimizer_dict[param] = optim_class(param_groups, **optim_kwargs)

        def optimizer_hook(param: "torch.nn.Parameter"):
            if param.grad is not None:
                optimizer_dict[param].step()
                optimizer_dict[param].zero_grad()

        for param in trainable_params:
            param.register_post_accumulate_grad_hook(optimizer_hook)

        optimizer = DummyOptimizer(lr=training_args.learning_rate, optimizer_dict=optimizer_dict)
    else:
        param_groups = [
            dict(params=nodecay_params, weight_decay=0.0),
            dict(params=decay_params, weight_decay=training_args.weight_decay),
            dict(params=galore_params, weight_decay=training_args.weight_decay, **galore_kwargs),
        ]
        optimizer = optim_class(param_groups, **optim_kwargs)

    logger.info_rank0(
        f"Using GaLore optimizer with args: {galore_kwargs}. "
        "It may cause hanging at the start of training, wait patiently."
    )
    return optimizer


def _create_apollo_optimizer(
    model: "PreTrainedModel",
    training_args: "TrainingArguments",
    finetuning_args: "FinetuningArguments",
) -> "torch.optim.Optimizer":
    if len(finetuning_args.apollo_target) == 1 and finetuning_args.apollo_target[0] == "all":
        apollo_targets = find_all_linear_modules(model, finetuning_args.freeze_vision_tower)
    else:
        apollo_targets = finetuning_args.apollo_target

    apollo_params: list[torch.nn.Parameter] = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and any(target in name for target in apollo_targets):
            for param in module.parameters():
                if param.requires_grad and len(param.shape) > 1:
                    apollo_params.append(param)

    apollo_kwargs = {
        "rank": finetuning_args.apollo_rank,
        "proj": finetuning_args.apollo_proj,
        "proj_type": finetuning_args.apollo_proj_type,
        "update_proj_gap": finetuning_args.apollo_update_interval,
        "scale": finetuning_args.apollo_scale,
        "scale_type": finetuning_args.apollo_scale_type,
        "scale_front": finetuning_args.apollo_scale_front,
    }

    id_apollo_params = {id(param) for param in apollo_params}
    decay_params, nodecay_params = [], []  # they are non-apollo parameters
    trainable_params: list[torch.nn.Parameter] = []  # apollo_params + decay_params + nodecay_params
    decay_param_names = _get_decay_parameter_names(model)
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params.append(param)
            if id(param) not in id_apollo_params:
                if name in decay_param_names:
                    decay_params.append(param)
                else:
                    nodecay_params.append(param)

    _, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(training_args)

    if training_args.optim == "adamw_torch":
        optim_class = APOLLOAdamW
    else:
        raise NotImplementedError(f"Unknown optim: {training_args.optim}.")

    if finetuning_args.apollo_layerwise:
        logger.warning_rank0("The displayed gradient norm will be all zeros in layerwise APOLLO.")
        if training_args.gradient_accumulation_steps != 1:
            raise ValueError("Per-layer APOLLO does not support gradient accumulation.")

        optimizer_dict: dict[torch.Tensor, torch.optim.Optimizer] = {}
        for param in nodecay_params:
            param_groups = [dict(params=[param], weight_decay=0.0)]
            optimizer_dict[param] = optim_class(param_groups, **optim_kwargs)
        for param in decay_params:
            param_groups = [dict(params=[param], weight_decay=training_args.weight_decay)]
            optimizer_dict[param] = optim_class(param_groups, **optim_kwargs)
        for param in apollo_params:  # apollo params have weight decay
            param_groups = [dict(params=[param], weight_decay=training_args.weight_decay, **apollo_kwargs)]
            optimizer_dict[param] = optim_class(param_groups, **optim_kwargs)

        def optimizer_hook(param: "torch.nn.Parameter"):
            if param.grad is not None:
                optimizer_dict[param].step()
                optimizer_dict[param].zero_grad()

        for param in trainable_params:
            param.register_post_accumulate_grad_hook(optimizer_hook)

        optimizer = DummyOptimizer(lr=training_args.learning_rate, optimizer_dict=optimizer_dict)
    else:
        param_groups = [
            dict(params=nodecay_params, weight_decay=0.0),
            dict(params=decay_params, weight_decay=training_args.weight_decay),
            dict(params=apollo_params, weight_decay=training_args.weight_decay, **apollo_kwargs),
        ]
        optimizer = optim_class(param_groups, **optim_kwargs)

    logger.info_rank0(f"Using APOLLO optimizer with args: {apollo_kwargs}.")
    return optimizer


def _create_loraplus_optimizer(
    model: "PreTrainedModel",
    training_args: "TrainingArguments",
    finetuning_args: "FinetuningArguments",
) -> "torch.optim.Optimizer":
    default_lr = training_args.learning_rate
    loraplus_lr = training_args.learning_rate * finetuning_args.loraplus_lr_ratio
    embedding_lr = finetuning_args.loraplus_lr_embedding

    decay_param_names = _get_decay_parameter_names(model)
    param_dict: dict[str, list[torch.nn.Parameter]] = {
        "lora_a": [],
        "lora_b": [],
        "lora_b_nodecay": [],
        "embedding": [],
    }
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "lora_embedding_B" in name:
                param_dict["embedding"].append(param)
            elif "lora_B" in name or param.ndim == 1:
                if name in decay_param_names:
                    param_dict["lora_b"].append(param)
                else:
                    param_dict["lora_b_nodecay"].append(param)
            else:
                param_dict["lora_a"].append(param)

    optim_class, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(training_args)
    param_groups = [
        dict(params=param_dict["lora_a"], lr=default_lr, weight_decay=training_args.weight_decay),
        dict(params=param_dict["lora_b"], lr=loraplus_lr, weight_decay=training_args.weight_decay),
        dict(params=param_dict["lora_b_nodecay"], lr=loraplus_lr, weight_decay=0.0),
        dict(params=param_dict["embedding"], lr=embedding_lr, weight_decay=training_args.weight_decay),
    ]
    optimizer = optim_class(param_groups, **optim_kwargs)
    logger.info_rank0(f"Using LoRA+ optimizer with loraplus lr ratio {finetuning_args.loraplus_lr_ratio:.2f}.")
    return optimizer


def _create_coord_row_optimizer(
    model: "PreTrainedModel",
    training_args: "TrainingArguments",
    finetuning_args: "FinetuningArguments",
) -> "torch.optim.Optimizer":
    r"""Own learning rate for the trainable new-token rows (2026-12-04, new-token study).

    The rows added to the vocabulary (PEFT trainable tokens, parameter ``trainable_tokens_delta``) start from an
    initialisation, not from pretraining, and each row is a target only a few dozen times; the adapter starts from a
    working model. ``coord_row_lr_scale`` multiplies the learning rate of those rows only; every other trainable
    parameter keeps the Trainer's default grouping (weight decay on non-bias, non-norm weights). The scheduler scales
    both groups alike.
    """
    decay = set(_get_decay_parameter_names(model))
    rows, dec, nodec = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "trainable_tokens_delta" in name:
            rows.append(param)
        elif name in decay:
            dec.append(param)
        else:
            nodec.append(param)
    if not rows:
        raise ValueError("coord_row_lr_scale != 1 but no trainable_tokens_delta parameter was found.")
    lr = training_args.learning_rate
    optim_class, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(training_args)
    groups = [
        dict(params=dec, lr=lr, weight_decay=training_args.weight_decay),
        dict(params=nodec, lr=lr, weight_decay=0.0),
        dict(params=rows, lr=lr * finetuning_args.coord_row_lr_scale, weight_decay=0.0),
    ]
    optimizer = optim_class([g for g in groups if g["params"]], **optim_kwargs)
    logger.info_rank0(
        f"New-token rows: {len(rows)} tensor(s) at learning rate {lr * finetuning_args.coord_row_lr_scale:.2e} "
        f"({finetuning_args.coord_row_lr_scale:g} x the adapter's {lr:.2e})."
    )
    return optimizer


def _create_badam_optimizer(
    model: "PreTrainedModel",
    training_args: "TrainingArguments",
    finetuning_args: "FinetuningArguments",
) -> "torch.optim.Optimizer":
    decay_params, nodecay_params = [], []
    decay_param_names = _get_decay_parameter_names(model)
    for name, param in model.named_parameters():
        if param.requires_grad:
            if name in decay_param_names:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

    optim_class, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(training_args)
    param_groups = [
        dict(params=nodecay_params, weight_decay=0.0),
        dict(params=decay_params, weight_decay=training_args.weight_decay),
    ]

    if finetuning_args.badam_mode == "layer":
        from badam import BlockOptimizer  # type: ignore

        base_optimizer = optim_class(param_groups, **optim_kwargs)
        optimizer = BlockOptimizer(
            base_optimizer=base_optimizer,
            named_parameters_list=list(model.named_parameters()),
            block_prefix_list=None,
            switch_block_every=finetuning_args.badam_switch_interval,
            start_block=finetuning_args.badam_start_block,
            switch_mode=finetuning_args.badam_switch_mode,
            verbose=finetuning_args.badam_verbose,
            ds_zero3_enabled=is_deepspeed_zero3_enabled(),
        )
        logger.info_rank0(
            f"Using BAdam optimizer with layer-wise update, switch mode is {finetuning_args.badam_switch_mode}, "
            f"switch block every {finetuning_args.badam_switch_interval} steps, "
            f"default start block is {finetuning_args.badam_start_block}"
        )

    elif finetuning_args.badam_mode == "ratio":
        from badam import BlockOptimizerRatio  # type: ignore

        assert finetuning_args.badam_update_ratio > 1e-6
        optimizer = BlockOptimizerRatio(
            param_groups=param_groups,
            named_parameters_list=list(model.named_parameters()),
            update_ratio=finetuning_args.badam_update_ratio,
            mask_mode=finetuning_args.badam_mask_mode,
            verbose=finetuning_args.badam_verbose,
            include_embedding=False,
            **optim_kwargs,
        )
        logger.info_rank0(
            f"Using BAdam optimizer with ratio-based update, update ratio is {finetuning_args.badam_update_ratio}, "
            f"mask mode is {finetuning_args.badam_mask_mode}"
        )

    return optimizer


def _create_adam_mini_optimizer(
    model: "PreTrainedModel",
    training_args: "TrainingArguments",
) -> "torch.optim.Optimizer":
    from adam_mini import Adam_mini  # type: ignore

    hidden_size = getattr(model.config, "hidden_size", None)
    num_q_head = getattr(model.config, "num_attention_heads", None)
    num_kv_head = getattr(model.config, "num_key_value_heads", None)

    optimizer = Adam_mini(
        named_parameters=model.named_parameters(),
        lr=training_args.learning_rate,
        betas=(training_args.adam_beta1, training_args.adam_beta2),
        eps=training_args.adam_epsilon,
        weight_decay=training_args.weight_decay,
        model_sharding=is_fsdp_enabled() or is_deepspeed_zero3_enabled(),
        dim=hidden_size,
        n_heads=num_q_head,
        n_kv_heads=num_kv_head,
    )
    logger.info_rank0("Using Adam-mini optimizer.")
    return optimizer


def _create_muon_optimizer(
    model: "PreTrainedModel",
    training_args: "TrainingArguments",
) -> "torch.optim.Optimizer":
    from ..third_party.muon import Muon

    muon_params, adamw_params = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            # Use Muon for 2D parameters that aren't embeddings or heads
            if param.ndim == 2 and "embed" not in name and "lm_head" not in name:
                muon_params.append(param)
            else:
                adamw_params.append(param)

    optimizer = Muon(
        lr=training_args.learning_rate,
        wd=training_args.weight_decay,
        muon_params=muon_params,
        adamw_params=adamw_params,
        adamw_betas=(training_args.adam_beta1, training_args.adam_beta2),
        adamw_eps=training_args.adam_epsilon,
    )
    logger.info_rank0(
        f"Using Muon optimizer with {len(muon_params)} Muon params and {len(adamw_params)} AdamW params."
    )
    return optimizer


def create_custom_optimizer(
    model: "PreTrainedModel",
    training_args: "TrainingArguments",
    finetuning_args: "FinetuningArguments",
) -> Optional["torch.optim.Optimizer"]:
    if finetuning_args.use_galore:
        return _create_galore_optimizer(model, training_args, finetuning_args)

    if finetuning_args.use_apollo:
        return _create_apollo_optimizer(model, training_args, finetuning_args)

    if finetuning_args.loraplus_lr_ratio is not None:
        return _create_loraplus_optimizer(model, training_args, finetuning_args)

    if getattr(finetuning_args, "coord_row_lr_scale", 1.0) != 1.0:
        return _create_coord_row_optimizer(model, training_args, finetuning_args)

    if finetuning_args.use_badam:
        return _create_badam_optimizer(model, training_args, finetuning_args)

    if finetuning_args.use_adam_mini:
        return _create_adam_mini_optimizer(model, training_args)

    if finetuning_args.use_muon:
        return _create_muon_optimizer(model, training_args)


def create_custom_scheduler(
    training_args: "TrainingArguments",
    num_training_steps: int,
    optimizer: Optional["torch.optim.Optimizer"] = None,
) -> None:
    if training_args.lr_scheduler_type == "warmup_stable_decay":
        num_warmup_steps = training_args.get_warmup_steps(num_training_steps)
        remaining_steps = num_training_steps - num_warmup_steps
        num_stable_steps = remaining_steps // 3  # use 1/3 for stable by default
        num_decay_steps = remaining_steps - num_stable_steps
        scheduler_kwargs = training_args.lr_scheduler_kwargs or {}
        default_kwargs = {
            "num_stable_steps": num_stable_steps,
            "num_decay_steps": num_decay_steps,
        }
        for key, value in default_kwargs.items():
            if key not in scheduler_kwargs:
                scheduler_kwargs[key] = value

        training_args.lr_scheduler_kwargs = scheduler_kwargs

    if optimizer is not None and isinstance(optimizer, DummyOptimizer):
        optimizer_dict = optimizer.optimizer_dict
        scheduler_dict: dict[torch.nn.Parameter, torch.optim.lr_scheduler.LRScheduler] = {}

        for param in optimizer_dict.keys():
            scheduler_dict[param] = get_scheduler(
                training_args.lr_scheduler_type,
                optimizer=optimizer_dict[param],
                num_warmup_steps=training_args.get_warmup_steps(num_training_steps),
                num_training_steps=num_training_steps,
                scheduler_specific_kwargs=training_args.lr_scheduler_kwargs,
            )

        def scheduler_hook(param: "torch.nn.Parameter"):
            scheduler_dict[param].step()

        for param in optimizer_dict.keys():
            param.register_post_accumulate_grad_hook(scheduler_hook)


def get_batch_logps(
    logits: "torch.Tensor",
    labels: "torch.Tensor",
    label_pad_token_id: int = IGNORE_INDEX,
    ld_alpha: Optional[float] = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    r"""Compute the log probabilities of the given labels under the given logits.

    Returns:
        logps: A tensor of shape (batch_size,) containing the sum of log probabilities.
        valid_length: A tensor of shape (batch_size,) containing the number of non-masked tokens.

    """
    if logits.shape[:-1] != labels.shape:
        raise ValueError("Logits (batchsize x seqlen) and labels must have the same shape.")

    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]
    loss_mask = labels != label_pad_token_id
    labels[labels == label_pad_token_id] = 0  # dummy token
    per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)

    valid_length = loss_mask.sum(-1)
    if ld_alpha is not None:
        num_examples = labels.shape[0] // 2
        chosen_lengths = valid_length[:num_examples]
        rejected_lengths = valid_length[num_examples:]
        min_lengths = torch.min(chosen_lengths, rejected_lengths)
        start_positions = torch.argmax(loss_mask.int(), dim=1)
        public_lengths = start_positions + torch.cat([min_lengths, min_lengths], dim=0)

        seq_len = labels.shape[-1]
        position_ids = torch.arange(seq_len, device=per_token_logps.device).expand_as(per_token_logps)

        ld_mask = position_ids < public_lengths.unsqueeze(1)
        front_mask = (ld_mask * loss_mask).float()
        rear_mask = (~ld_mask * loss_mask).float()

        front_logps = (per_token_logps * front_mask).sum(-1)
        rear_logps = (per_token_logps * rear_mask).sum(-1)
        logps = front_logps + ld_alpha * rear_logps
    else:
        logps = (per_token_logps * loss_mask).sum(-1)

    return logps, valid_length


def dft_loss_func(
    outputs: "torch.Tensor", labels: "torch.Tensor", num_items_in_batch: Optional["torch.Tensor"] = None
):
    logits = outputs.get("logits")
    if logits is None:
        return outputs.get("loss", torch.tensor(0.0))

    logits = logits.float()
    vocab_size = logits.size(-1)
    labels = torch.nn.functional.pad(labels, (0, 1), value=-100)
    shift_labels = labels[..., 1:].contiguous()
    logits = logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1)
    shift_labels = shift_labels.to(logits.device)

    loss = _dft_cross_entropy(logits, shift_labels, num_items_in_batch)
    return loss


def _dft_cross_entropy(
    source: "torch.Tensor",
    target: "torch.Tensor",
    num_items_in_batch: Optional["torch.Tensor"] = None,
    ignore_index: int = -100,
) -> "torch.Tensor":
    per_token_loss = torch.nn.functional.cross_entropy(source, target, ignore_index=ignore_index, reduction="none")
    valid_mask = target != ignore_index
    if not valid_mask.any():
        return torch.tensor(0.0, device=source.device, dtype=source.dtype)

    valid_losses = per_token_loss[valid_mask]

    with torch.no_grad():
        target_probs = torch.exp(-valid_losses)

    weighted_losses = valid_losses * target_probs

    if num_items_in_batch is not None:
        total_loss = weighted_losses.sum()
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(total_loss.device)
        loss = total_loss / num_items_in_batch
    else:
        loss = weighted_losses.mean()
    return loss



def _iter_expected_boxes(
    logits: "torch.Tensor",
    shift_labels: "torch.Tensor",
    coord_lo: int,
    coord_hi: int,
):
    r"""Yield ``(pred_box, target_box)`` in [0, 1] for every sample carrying a full bbox.

    The box is the FIRST four coordinate tokens of the sample, which is where ``bbox_1000``
    sits in the emitted JSON; the point coordinates that follow are ignored. Each predicted
    coordinate is decoded by EXPECTATION over the bins (the GFL/DFL integral).
    """
    n_bins = coord_hi - coord_lo + 1
    bins = torch.arange(n_bins, device=logits.device, dtype=logits.dtype)
    coord_mask = (shift_labels >= coord_lo) & (shift_labels <= coord_hi)

    for b in range(logits.size(0)):
        positions = coord_mask[b].nonzero(as_tuple=True)[0][:4]
        if positions.numel() < 4:
            continue

        probs = torch.softmax(logits[b, positions, coord_lo : coord_hi + 1], dim=-1)
        pred = (probs * bins).sum(dim=-1) / (n_bins - 1)
        target = (shift_labels[b, positions] - coord_lo).to(logits.dtype) / (n_bins - 1)
        yield pred, target


def expected_box_iou(
    logits: "torch.Tensor",
    shift_labels: "torch.Tensor",
    coord_lo: int,
    coord_hi: int,
) -> tuple[float, int]:
    r"""Mean plain IoU between the expectation-decoded boxes and their targets.

    Diagnostic only — computed under ``no_grad`` and never part of the loss. This is the
    number to watch during training: it says whether the boxes are actually landing on
    their targets, which a falling total loss does not.
    """
    ious = []
    with torch.no_grad():
        for pred, target in _iter_expected_boxes(logits, shift_labels, coord_lo, coord_hi):
            px1, px2 = torch.minimum(pred[0], pred[2]), torch.maximum(pred[0], pred[2])
            py1, py2 = torch.minimum(pred[1], pred[3]), torch.maximum(pred[1], pred[3])
            tx1, ty1, tx2, ty2 = target
            inter = (torch.clamp(torch.minimum(px2, tx2) - torch.maximum(px1, tx1), min=0)
                     * torch.clamp(torch.minimum(py2, ty2) - torch.maximum(py1, ty1), min=0))
            union = (px2 - px1) * (py2 - py1) + (tx2 - tx1) * (ty2 - ty1) - inter
            ious.append((inter / (union + 1e-7)).item())

    return (sum(ious) / len(ious), len(ious)) if ious else (0.0, 0)



def _grid_kernel(n_bins: int, step: int, device, dtype) -> "torch.Tensor":
    r"""[nodes, bins] triangular weights: bin k gives 1 - |k - node| / step to each node within one step (columns sum to 1)."""
    nodes = torch.arange(0, n_bins + step - 1, step, device=device, dtype=dtype)
    bins = torch.arange(n_bins, device=device, dtype=dtype)
    return (1 - (bins[None, :] - nodes[:, None]).abs() / step).clamp_min(0)


_ANNOT_STAT = {"hit": 0, "miss": 0}


_DIGIT_TREE_CACHE: dict = {}
_DIGIT_STAT = {"runs": 0, "nokey": 0}


def _digit_tree_targets(sigma: float, n_max: int = 1000, frame: int = -1, shape: str = "gauss") -> list:
    r"""Digit-tree factorisation of a Gaussian target over the integer values 0..n_max (2026-12-04).

    The digit arm writes a coordinate as its decimal string. A soft target over VALUES, q(v') ~ N(v, sigma^2), is
    expressed on that string by the chain rule: after the first t digits of the label, the next symbol is digit d with
    probability q(values whose string starts with prefix + d) / q(values whose string starts with prefix), and the
    number ends there with probability q(value(prefix)) / q(values whose string starts with prefix). Returns
    ``tab[v][t]`` = 11 probabilities (digits 0-9, then "ends here") for t = 0..len(str(v)). This is the same target the
    token arm gets from coord_soft_sigma, on the digit vocabulary (the control for "does the soft target need a ruler").
    """
    key = (float(sigma), int(n_max), int(frame), str(shape))
    if key in _DIGIT_TREE_CACHE:
        return _DIGIT_TREE_CACHE[key]
    vals = torch.arange(n_max + 1, dtype=torch.float64)
    strs = [str(v) for v in range(n_max + 1)]
    # width per centre: `frame` >= 0 keeps a one-hot target for labels within that many ticks of the image frame;
    # shape "laplace" = exp(-|d| / sigma) (peaked, heavy tails), "gauss" = exp(-d^2 / 2 sigma^2). Same rule as the ruler.
    sig = torch.full((n_max + 1, 1), max(float(sigma), 1e-6), dtype=torch.float64)
    if frame >= 0:
        sig[(vals <= frame) | (vals >= n_max - frame)] = 1e-2
    z = (vals[None] - vals[:, None]).abs() / sig  # [centre, value]
    q = torch.exp(-z) if shape == "laplace" else torch.exp(-0.5 * z**2)
    q = q / q.sum(-1, keepdim=True)
    prefixes = sorted({st[:k] for st in strs for k in range(len(st) + 1)})
    pid = {pf: i for i, pf in enumerate(prefixes)}
    member = torch.zeros(len(prefixes), n_max + 1, dtype=torch.float64)
    for v, st in enumerate(strs):
        for k in range(len(st) + 1):
            member[pid[st[:k]], v] = 1.0
    mass = q @ member.T  # [centre, prefix]: target mass on the values that start with the prefix
    tab = []
    for v, st in enumerate(strs):
        rows = torch.zeros(len(st) + 1, 11, dtype=torch.float64)
        for t in range(len(st) + 1):
            pf = st[:t]
            tot = mass[v, pid[pf]]
            for d in range(10):
                j = pid.get(pf + str(d))
                if j is not None:
                    rows[t, d] = mass[v, j] / tot
            if pf in pid and pf != "" and str(int(pf)) == pf:
                rows[t, 10] = q[v, int(pf)] / tot
        tab.append(rows.float())
    _DIGIT_TREE_CACHE[key] = tab
    return tab


def _digit_runs(row: list, digit_ids: list, key_ids: list, skip_prev_id: int, ignore_index: int = IGNORE_INDEX) -> list:
    """Coordinate numbers in one label row of the digit arm: (start, end, value) of every run of digit tokens after the
    box key, skipping the "_1000" of the later keys (runs preceded by ``skip_prev_id``). ``end`` is the terminator."""
    dig = {t: k for k, t in enumerate(digit_ids)}
    n, m = len(row), len(key_ids)
    start = next((i + m for i in range(n - m + 1) if row[i : i + m] == key_ids), -1)
    if start < 0:
        return []
    out, t = [], start
    while t < n:
        if row[t] not in dig:
            t += 1
            continue
        e = t
        while e < n and row[e] in dig:
            e += 1
        st = "".join(str(dig[x]) for x in row[t:e])
        if row[t - 1] != skip_prev_id and e < n and row[e] != ignore_index and str(int(st)) == st and int(st) <= 1000:
            out.append((t, e, int(st)))
        t = e
    return out


def _box_ruler_scores(z, q, rign_weight, window_weight):
    """z and q have shape [boxes, 4, bins]. Return per-edge RPS and summed extra log scores."""
    prob = z.softmax(-1)
    target_cdf = q.cumsum(-1)[..., :-1]
    rps = (prob.cumsum(-1)[..., :-1] - target_cdf).square().mean(-1)
    extra = z.new_zeros(())
    if rign_weight:
        # Compute both tails in log space, including the right tail of the soft target.
        left = z.logcumsumexp(-1)[..., :-1]
        right = z.flip([-1]).logcumsumexp(-1).flip([-1])[..., 1:]
        odds = left - right
        target_sf = q.flip([-1]).cumsum(-1).flip([-1])[..., 1:]
        score = target_cdf * F.softplus(-odds) + target_sf * F.softplus(odds)
        extra = extra + rign_weight * score.mean(-1).sum()
    if window_weight:
        # All K+20 possible jittered observations are kept, including the tails beyond both endpoints.
        width = 21
        padding = (width - 1, width - 1)
        x1 = z[:, 0]
        windows = F.pad(x1, padding, value=-float("inf")).unfold(-1, width, 1)
        log_mass = windows.logsumexp(-1) - x1.logsumexp(-1, keepdim=True)
        observation_q = F.pad(q[:, 0], padding).unfold(-1, width, 1).mean(-1)
        # The log score differs from CE(Uq, Up) by the constant -log(width).
        extra = extra - window_weight * (observation_q * log_mass).sum()
    return rps, extra


def ntl_loss_func(
    outputs,
    labels: "torch.Tensor",
    num_items_in_batch: Optional["torch.Tensor"] = None,
    *,
    ntl_weight: float = 0.25,
    coord_lo: int = 0,
    coord_hi: int = 0,
    ignore_index: int = IGNORE_INDEX,
    coord_soft_sigma: float = 0.0,
    ntl_target_sigma: float = 0.0,
    ntl_rps: bool = False,
    ntl_rps_box_only: bool = False,
    ntl_box_rign_weight: float = 0.0,
    ntl_x1_window_weight: float = 0.0,
    ntl_scale_ref: float = 0.0,
    ntl_eiou_weight: float = 0.0,
    coord_noise_sigma: float = 0.0,
    ntl_pyramid: float = 0.0,
    coord_grid_weight: float = 0.0,
    coord_grid_step: int = 10,
    coord_grid_box_only: bool = False,
    coord_annot: Optional[dict] = None,
    coord_annot_sigma0: float = 2.0,
    coord_annot_kappa: float = 0.75,
    coord_annot_sigma_max: float = 12.0,
    coord_annot_beta: float = 0.0,
    coord_annot_point_sigma: float = 5.0,
    coord_soft_frame: int = -1,
    coord_soft_shape: str = "gauss",
    coord_ce_block_only: bool = False,
    coord_text_mask: bool = False,
    coord_read_digits: bool = False,
    digit_soft_sigma: float = 0.0,
    digit_ids: Optional[list] = None,
    digit_key_ids: Optional[list] = None,
    digit_skip_prev_id: int = -1,
):
    r"""Cross-entropy plus Number Token Loss (NTL).

    Variants (all off by default = the original NTL): ntl_target_sigma (W1 to a Gaussian target), ntl_rps (squared
    CDF gap), ntl_scale_ref (IoU-aware per-coordinate weight ref/side). See the branch comments.

    coord_soft_sigma > 0 (added 2026-11-30): at coordinate positions the one-hot CE is replaced by CE to a
    Gaussian target N(target, sigma^2) over the coord block (annotator-noise-aware labels). Rationale and
    measurements (internal notes; one-hot CE has no dead band: ~equal gradient at 0 and
    200 bins offset, drives memorisation of annotation noise and over-confident coord beliefs).

    ``total = CE + ntl_weight * NTL``.

    CE is the standard next-token loss over the full vocabulary. NTL acts only where the
    target token is a coordinate token in the contiguous block ``[coord_lo, coord_hi]``
    (value(id) = id - coord_lo). For each such position we take the softmax over just the
    coordinate columns (a distribution over the ordered bins 0..1000) and penalise the
    Wasserstein-1 distance to the one-hot target, which for a point-mass target equals
    ``E_p[|bin - target|]`` — the expected absolute coordinate error, normalised to [0, 1]
    by the axis length. This makes predicting 199 for target 200 cheap and 800 expensive,
    unlike plain CE.

    A differentiable geometric (DIoU) term used to live here as a third summand. It was
    removed on 2026-07-29: a clean A/B on Qwen3.5-2B under the SOTA conditions scored
    80.77 vs 80.90 bbox IoU, i.e. -0.13 with CI [-0.77, +0.50] — a tie, matching the
    literature ceiling of ~1 AP for loss-side changes. ``expected_box_iou`` survives it as
    a pure diagnostic; it never contributed to the gradient.

    Both terms are normalised by the SAME denominator so that summing micro-batch losses
    stays correct and the effective weight does not scale with
    ``gradient_accumulation_steps``.
    """
    logits = outputs.get("logits")
    if logits is None:
        return outputs.get("loss", torch.tensor(0.0))

    vocab_size = logits.size(-1)
    labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
    shift_labels_2d = labels[..., 1:].contiguous().to(logits.device)  # [B, T], for the box_IoU log
    if logits.size(1) < shift_labels_2d.size(1):  # logits_to_keep: logits cover only the last K positions
        shift_labels_2d = shift_labels_2d[:, -logits.size(1):].contiguous()
    if coord_read_digits and coord_lo >= 0 and digit_ids:
        # Ruler head on a digit reader (2026-12-04). The sequence carries the coordinate as its digit string
        # (so a written value is READ through the pretrained digit pathway), but the value is DECIDED on the ruler: the
        # position that predicts the first digit gets the target <coord_v> (soft target / NTL / CDF-IoU apply unchanged
        # below), the positions that predict the remaining digits are not supervised (decoding writes the digits of the
        # decision, eval_arm --ruler-digits), the terminator keeps its CE. The 1,001 rows are then pure output rows.
        lab = shift_labels_2d.clone()
        for b in range(lab.size(0)):
            for t0, e, v in _digit_runs(lab[b].tolist(), digit_ids, digit_key_ids, digit_skip_prev_id, ignore_index):
                lab[b, t0] = coord_lo + v
                if e > t0 + 1:
                    lab[b, t0 + 1 : e] = ignore_index
        shift_labels_2d = lab
    shift_labels = shift_labels_2d.view(-1)
    logits_3d = logits  # [B, T, V], for the box_IoU log (kept in model dtype)
    # Memory (2026-11-30): only supervised positions are upcast to fp32. Casting the full [T, V] logits
    # (T ~ 6k image+text tokens, V ~ 249k) needs ~6 GB and OOMs on 24 GB cards; the loss value is unchanged.
    valid_full = shift_labels != ignore_index
    logits = logits.reshape(-1, vocab_size)[valid_full].float()
    shift_labels = shift_labels[valid_full]

    valid_mask = shift_labels != ignore_index
    if coord_text_mask and coord_lo >= 0:
        # Partitioned softmax (2026-12-04). Measured on dev: token arms answer the question 0.8-1.8 points
        # worse than the digit arm (VQA accuracy; rows-first sLPFT -3.0), and in a tied table every new row receives a
        # push-away gradient at EVERY supervised text position (Press & Wolf 2017; rare-token degeneration, Yu et al.
        # 2022). Here a text position does not see the 1,001 coordinate rows at all: no competition with the words, no
        # push-away on the rows. Coordinate positions keep the full vocabulary (the model still learns THAT a coordinate
        # comes there). Inference must then forbid coordinate tokens outside coordinate slots (eval_arm --coord-grammar).
        tpos = valid_mask & ((shift_labels < coord_lo) | (shift_labels > coord_hi))
        if bool(tpos.any()):
            col = torch.zeros(vocab_size, dtype=torch.bool, device=logits.device)
            col[coord_lo : coord_hi + 1] = True
            logits = logits.masked_fill(tpos[:, None] & col[None, :], float("-inf"))
    # These variants reuse the exact target of the existing full-vocabulary CE branch.
    if ntl_rps_box_only and (not ntl_rps or ntl_target_sigma or ntl_scale_ref):
        raise ValueError("Box-only RPS needs ntl_rps and uses the CE target and uniform threshold weights.")
    if (ntl_box_rign_weight or ntl_x1_window_weight) and not ntl_rps_box_only:
        raise ValueError("The box RIGN and x1 window terms need ntl_rps_box_only.")
    soft_q = None
    # Dual soft targets (2026-12-06): in a Dual run (coordinate block present) a DIGIT record has no coordinate-token
    # target; with digit_soft_sigma > 0 it takes the digit-tree soft target below instead of one-hot CE. Off unless
    # digit_soft_sigma > 0 together with the coord block (digit_soft_with_coord); every existing arm is unchanged.
    if digit_soft_sigma > 0 and coord_lo >= 0 and shift_labels_2d.size(0) != 1:
        # the record kind is read from the whole batch: it is only well defined with one record per batch (bs 1, no packing)
        raise ValueError("digit_soft_with_coord needs per_device_train_batch_size: 1 and no packing.")
    dual_digit_soft = bool(digit_soft_sigma > 0 and coord_lo >= 0 and digit_ids is not None
                           and not bool((valid_mask & (shift_labels >= coord_lo) & (shift_labels <= coord_hi)).any()))
    if coord_annot is not None:
        # Annotator-aware ruler targets (2026-12-03). Each image was drawn by two annotators on a 400 x 500 canvas; the
        # official box is one of the two. Measured on dev: where the two agree on the region, their edges still differ by
        # a median of 4 ticks (10% of edges: > 21), and the model's edge error tracks that gap bin by bin. One-hot CE on
        # 1,001 bins therefore asks for precision the labels do not have (memorised, over-confident spikes).
        # Target for a box edge = Gaussian centred on the official edge whose width follows THIS edge's annotator gap:
        #   sigma = min(sqrt(sigma0^2 + (kappa * |gap|)^2), sigma_max)        (annotators agree: IoU >= 0.5)
        # so crisp edges stay sharp and ambiguous ones are soft; the kernel is symmetric, the median stays on the label.
        # When the annotators chose different regions (IoU < 0.5) and beta > 0, the target is the two-mode mixture
        #   (1 - beta) * N(official, sigma0) + beta * N(other annotator, sigma0),
        # i.e. the label keeps the majority but the model is not forced to deny the second reading of the image.
        # Click points (coordinates after the first four) get a fixed width; samples without a record get sigma0.
        cmask = valid_mask & (shift_labels >= coord_lo) & (shift_labels <= coord_hi)
        other = shift_labels.masked_fill(cmask, ignore_index)
        ce_sum = F.cross_entropy(logits, other, ignore_index=ignore_index, reduction="sum")
        if cmask.any():
            nb = coord_hi - coord_lo + 1
            logp = torch.log_softmax(logits[cmask], dim=-1)[:, coord_lo : coord_hi + 1]
            tg = shift_labels[cmask] - coord_lo  # [M] bins
            smp = torch.arange(shift_labels_2d.size(0), device=logits.device)[:, None].expand_as(shift_labels_2d)
            smp = smp.reshape(-1)[valid_full][cmask]
            sig = torch.full((tg.numel(),), float(coord_annot_sigma0), device=logits.device, dtype=logp.dtype)
            beta = torch.zeros_like(sig)
            alt = tg.clone()
            for sidx in smp.unique():
                idx = (smp == sidx).nonzero(as_tuple=True)[0]
                if idx.numel() > 4:
                    sig[idx[4:]] = coord_annot_point_sigma
                rec = coord_annot.get(",".join(str(v) for v in tg[idx].tolist())) if idx.numel() >= 4 else None
                _ANNOT_STAT["hit" if rec is not None else "miss"] += 1
                if rec is None:
                    continue
                gap = torch.tensor(rec["d"], device=logits.device)
                if rec["iou"] >= 0.5:
                    sg = torch.sqrt(coord_annot_sigma0**2 + (coord_annot_kappa * gap.to(logp.dtype).abs()) ** 2)
                    sig[idx[:4]] = sg.clamp(max=coord_annot_sigma_max)
                elif coord_annot_beta > 0:
                    beta[idx[:4]] = coord_annot_beta
                    alt[idx[:4]] = (tg[idx[:4]] + gap).clamp(0, nb - 1)
            kb = torch.arange(nb, device=logits.device, dtype=logp.dtype)
            sig = sig.clamp_min(1e-2)  # 0 = one-hot

            def _gauss(c):
                q = torch.exp(-0.5 * ((kb[None] - c.to(logp.dtype)[:, None]) / sig[:, None]) ** 2)
                return q / q.sum(-1, keepdim=True)

            q = _gauss(tg)
            if bool((beta > 0).any()):
                q = (1 - beta)[:, None] * q + beta[:, None] * _gauss(alt)
            soft_q = q
            ce_sum = ce_sum - (q * logp).sum()
    elif coord_soft_sigma > 0 and not dual_digit_soft:
        cmask = valid_mask & (shift_labels >= coord_lo) & (shift_labels <= coord_hi)
        other = shift_labels.masked_fill(cmask, ignore_index)
        ce_sum = F.cross_entropy(logits, other, ignore_index=ignore_index, reduction="sum")
        if cmask.any():
            nb = coord_hi - coord_lo + 1
            logp = torch.log_softmax(logits[cmask], dim=-1)[:, coord_lo : coord_hi + 1]
            kb = torch.arange(nb, device=logits.device, dtype=logp.dtype)
            tg = (shift_labels[cmask] - coord_lo).to(logp.dtype)
            sig = torch.full_like(tg, float(coord_soft_sigma))
            if coord_soft_frame >= 0:
                # Frame-aware width (2026-12-04): a label within `coord_soft_frame` ticks of the image frame is
                # an exact value (the region is cut by the frame; measured: sigma 5 moves 7% of such edges off the frame),
                # so it keeps a one-hot target. Only interior labels, which carry the annotation noise, are widened.
                sig = torch.where((tg <= coord_soft_frame) | (tg >= nb - 1 - coord_soft_frame), torch.full_like(tg, 1e-2), sig)
            # Kernel shape (2026-12-04): the two annotators' interior edges differ like a Laplace law (peaked,
            # heavy tails; median gap 9 ticks, 10% above 35), not like a Gaussian. "laplace" = exp(-|d| / sigma).
            z = (kb[None] - tg[:, None]).abs() / sig[:, None]
            q = torch.exp(-z) if coord_soft_shape == "laplace" else torch.exp(-0.5 * z**2)
            q = q / q.sum(-1, keepdim=True)
            soft_q = q
            ce_sum = ce_sum - (q * logp).sum()
    elif coord_noise_sigma > 0:
        # Noise-channel likelihood (2026-12-03): the annotated bin y is a noisy copy of the true edge j,
        # P(y | j) = K_sigma(y - j) (normalised over y). Coord CE becomes -log sum_j p(j) K(y | j): the model is rewarded
        # for mass near y, but its optimum is the de-noised (sharp) edge, not the blurred target of soft-label CE.
        cmask = valid_mask & (shift_labels >= coord_lo) & (shift_labels <= coord_hi)
        other = shift_labels.masked_fill(cmask, ignore_index)
        ce_sum = F.cross_entropy(logits, other, ignore_index=ignore_index, reduction="sum")
        if cmask.any():
            nb = coord_hi - coord_lo + 1
            logp = torch.log_softmax(logits[cmask], dim=-1)[:, coord_lo : coord_hi + 1]  # full-vocab log p, block cols
            kb = torch.arange(nb, device=logits.device, dtype=logp.dtype)
            logk = -0.5 * ((kb[None, :] - kb[:, None]) / coord_noise_sigma) ** 2  # [y, j]
            logk = logk - torch.logsumexp(logk, dim=0, keepdim=True)  # normalise over y for each true j
            y = shift_labels[cmask] - coord_lo
            ce_sum = ce_sum - torch.logsumexp(logp + logk[y], dim=-1).sum()
    elif digit_soft_sigma > 0:
        # Digit arm control (2026-12-04): the SAME Gaussian target over values that coord_soft_sigma puts on the ruler,
        # written on the digit string by the chain rule (see _digit_tree_targets). Positions: every digit of every
        # coordinate number after the box key, and the token that ends the number. Everything else keeps one-hot CE.
        tab = _digit_tree_targets(digit_soft_sigma, frame=coord_soft_frame, shape=coord_soft_shape)
        n_t = shift_labels_2d.size(1)
        sub = torch.cumsum(valid_full.long(), 0) - 1  # flat [B * T] position -> row in `logits`
        sel, cols, qs = [], [], []
        for b in range(shift_labels_2d.size(0)):
            runs = _digit_runs(shift_labels_2d[b].tolist(), digit_ids, digit_key_ids, digit_skip_prev_id, ignore_index)
            _DIGIT_STAT["runs" if runs else "nokey"] += max(len(runs), 1)
            for t0, e, v in runs:
                term = int(shift_labels_2d[b, e])
                for k in range(e - t0 + 1):
                    sel.append(b * n_t + t0 + k)
                    cols.append(list(digit_ids) + [term])
                    qs.append(tab[v][k])
        if sel:
            rows = sub[torch.tensor(sel, device=logits.device)]
            smask = torch.zeros_like(valid_mask)
            smask[rows] = True
            other = shift_labels.masked_fill(smask, ignore_index)
            ce_sum = F.cross_entropy(logits, other, ignore_index=ignore_index, reduction="sum")
            lp = torch.log_softmax(logits[rows], dim=-1).gather(1, torch.tensor(cols, device=logits.device))
            ce_sum = ce_sum - (torch.stack(qs).to(lp) * lp).sum()
        else:
            ce_sum = F.cross_entropy(logits, shift_labels, ignore_index=ignore_index, reduction="sum")
    elif coord_ce_block_only and coord_lo >= 0:
        # Division of labour stated in the journal draft (Sec. 3.4), made literal (2026-12-04): at a coordinate position
        # cross-entropy only decides THAT a coordinate token comes here (the log of the mass on the whole block); WHICH
        # value is left entirely to the number token loss below. Every other position keeps ordinary cross-entropy.
        cmask = valid_mask & (shift_labels >= coord_lo) & (shift_labels <= coord_hi)
        other = shift_labels.masked_fill(cmask, ignore_index)
        ce_sum = F.cross_entropy(logits, other, ignore_index=ignore_index, reduction="sum")
        if cmask.any():
            lsm = torch.log_softmax(logits[cmask], dim=-1)[:, coord_lo : coord_hi + 1]
            ce_sum = ce_sum - torch.logsumexp(lsm, dim=-1).sum()
    else:
        ce_sum = F.cross_entropy(logits, shift_labels, ignore_index=ignore_index, reduction="sum")
    if ntl_pyramid > 0:
        # Pyramid log-score (2026-12-03): extra CE on the coord-block mass pooled into blocks of 4 / 16 / 64 bins, i.e. the
        # coarse-to-fine signal digit strings get for free, on one atomic token. Same optimum as CE; data-efficiency only.
        pm = valid_mask & (shift_labels >= coord_lo) & (shift_labels <= coord_hi)
        if pm.any():
            lp = torch.log_softmax(logits[pm], dim=-1)[:, coord_lo : coord_hi + 1]
            y = shift_labels[pm] - coord_lo
            for blk in (4, 16, 64):
                nblk = (lp.size(-1) + blk - 1) // blk
                pad = nblk * blk - lp.size(-1)
                lpp = torch.nn.functional.pad(lp, (0, pad), value=float("-inf")).view(lp.size(0), nblk, blk)
                ce_sum = ce_sum - ntl_pyramid * torch.logsumexp(lpp, -1).gather(1, (y // blk)[:, None]).sum()
    if coord_grid_weight > 0:
        # Grid log-score (2026-12-03; DFL-style two-node target, Li et al. 2020): extra CE on the coord-block mass
        # projected onto nodes every `coord_grid_step` bins. Each bin shares its mass between its two neighbouring nodes
        # by distance (triangular kernel) and the target bin is projected the same way. A sharp prediction on the target
        # still minimises it (unlike a blurred soft label), while mass within one step of the target now earns credit:
        # the 10-bin level of the precision ladder gets its own gradient on one atomic token. Interior targets only
        # (frame ticks 0..5 / 995..1000 keep plain CE: a frame edge is an exact value, not a neighbourhood).
        gm = valid_mask & (shift_labels >= coord_lo + 6) & (shift_labels <= coord_hi - 6)
        if coord_grid_box_only:
            # the box = the first four coordinate targets of a sample; the click points come after it
            allc = valid_mask & (shift_labels >= coord_lo) & (shift_labels <= coord_hi)
            smp = torch.arange(shift_labels_2d.size(0), device=logits.device)[:, None].expand_as(shift_labels_2d)
            smp = smp.reshape(-1)[valid_full]
            rank = torch.full_like(shift_labels, 4)
            for s in smp.unique():
                ms = allc & (smp == s)
                rank[ms] = torch.arange(int(ms.sum()), device=logits.device, dtype=rank.dtype)
            gm = gm & (rank < 4)
        if gm.any():
            # Log domain throughout (second researcher's check, 12-03): a probability floor on the projected mass
            # zeroes this term's gradient exactly when the prediction is furthest from the target.
            ltri = _grid_kernel(coord_hi - coord_lo + 1, coord_grid_step, logits.device, logits.dtype).log()  # [nodes, bins]
            lp = torch.log_softmax(logits[gm], dim=-1)[:, coord_lo : coord_hi + 1]  # full-vocab log p, block columns
            y = shift_labels[gm] - coord_lo
            m0 = torch.div(y, coord_grid_step, rounding_mode="floor")
            m1 = (m0 + 1).clamp_max(ltri.size(0) - 1)
            f = (y - m0 * coord_grid_step).to(lp.dtype) / coord_grid_step  # share of the target on the upper node
            ln0 = torch.logsumexp(lp + ltri[m0], dim=-1)  # log of the mass projected on the lower node
            ln1 = torch.logsumexp(lp + ltri[m1], dim=-1)
            ce_sum = ce_sum - coord_grid_weight * ((1 - f) * ln0 + f * ln1).sum()
    if num_items_in_batch is not None:
        denom = num_items_in_batch.to(logits.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        ce = ce_sum / denom
    else:
        denom = valid_mask.sum().clamp(min=1)
        ce = ce_sum / denom

    eiou_term, eiou_mean = 0.0, float("nan")
    box_log_term = 0.0
    coord_mask = valid_mask & (shift_labels >= coord_lo) & (shift_labels <= coord_hi)
    if coord_mask.any():
        n_bins = coord_hi - coord_lo + 1
        coord_logits = logits[coord_mask][:, coord_lo : coord_hi + 1]  # [M, n_bins]
        probs = torch.softmax(coord_logits, dim=-1)
        bins = torch.arange(n_bins, device=logits.device, dtype=probs.dtype)
        targets = (shift_labels[coord_mask] - coord_lo).to(probs.dtype)
        if ntl_rps_box_only:
            # Screen records are unpacked, with bbox before clicks. Group within each sample after the label shift.
            sample = torch.arange(shift_labels_2d.size(0), device=logits.device)[:, None].expand_as(shift_labels_2d)
            sample = sample.reshape(-1)[valid_full][coord_mask]
            _, counts = sample.unique_consecutive(return_counts=True)
            starts = (counts.cumsum(0) - counts)[counts >= 4]
            idx = starts[:, None] + torch.arange(4, device=logits.device)
            if soft_q is None:
                box_q = F.one_hot(targets[idx].long(), num_classes=n_bins).to(coord_logits.dtype)
            else:
                box_q = soft_q[idx]
            wass, extra = _box_ruler_scores(coord_logits[idx], box_q, ntl_box_rign_weight, ntl_x1_window_weight)
            box_log_term = extra / denom
        elif ntl_target_sigma > 0 or ntl_rps:
            # Distributional W1 ("ruler" variants, 2026-12-02). In 1-D, W1(p, q) = sum_k |F_p(k) - F_q(k)|,
            # so with a point-mass q this equals E_p|k - c| (the plain branch below) exactly. ntl_target_sigma > 0 makes
            # q a Gaussian of that width (annotator noise ~5 bins): the loss then has a dead band inside the noise.
            # ntl_rps squares the CDF gap (ranked probability score), which keeps a gradient on far mass.
            if ntl_target_sigma > 0:
                q = torch.exp(-0.5 * ((bins[None] - targets[:, None]) / ntl_target_sigma) ** 2)
                q = q / q.sum(-1, keepdim=True)
            else:
                q = (bins[None] == targets[:, None]).to(probs.dtype)
            gap = torch.cumsum(probs, -1) - torch.cumsum(q, -1)
            wass = (gap.square() if ntl_rps else gap.abs()).sum(-1) / (n_bins - 1)
        else:
            dist = (bins.unsqueeze(0) - targets.unsqueeze(1)).abs() / (n_bins - 1)  # [M, n_bins] in [0, 1]
            wass = (probs * dist).sum(dim=-1)  # [M] per-coord normalized error E_p[|bin-target|]/(n_bins-1) in [0,1]
        if ntl_scale_ref > 0:
            # IoU-aware weight: one bin of edge error costs ~1/side of IoU, so weight each coordinate by ref/side of its
            # sample's target box on the same axis (box = first 4 coords; coords alternate x, y). First-order IoU loss.
            sample = torch.arange(shift_labels_2d.size(0), device=logits.device)[:, None].expand_as(shift_labels_2d)
            sample = sample.reshape(-1)[valid_full][coord_mask]
            w = torch.ones_like(wass)
            for s in sample.unique():
                idx = (sample == s).nonzero(as_tuple=True)[0]
                if idx.numel() < 4:
                    continue
                t = targets[idx[:4]]
                side = torch.stack([(t[2] - t[0]).abs(), (t[3] - t[1]).abs()]).clamp(min=1.0)  # x side, y side
                axis = torch.arange(idx.numel(), device=logits.device) % 2
                w[idx] = (ntl_scale_ref / side[axis]).clamp(0.5, 10.0)
            wass = wass * w
        # Normalize by the SAME denom as CE (num_items_in_batch) so summing micro-batch losses stays
        # correct and the effective weight does NOT scale with gradient_accumulation_steps. This makes
        # lambda mean "NTL gradient per coord position relative to CE's" -> lambda=1 is balanced.
        ntl = wass.sum() / denom
        mean_wass = wass.mean() if wass.numel() else wass.sum()
        if ntl_eiou_weight > 0:
            # CDF-IoU (2026-12-03): exact expected (G)IoU of the box read through the ruler's CDFs.
            # Ordered bins give F(t) = P(c <= t); with x1, x2 independent, P(t in [x1, x2)) = F_x1(t) * (1 - F_x2(t)),
            # so E[overlap], E[length] and E[enclosing length] per axis are sums over t, and E[I], E[U], E[C] are
            # products over the two axes. Loss = -log(E[I]/E[U]) + (E[C] - E[U]) / E[C], per box (= first 4 coords).
            # Log form keeps CE-strength gradients; a small box sums few cells, so its gradient is larger (box units).
            sample = torch.arange(shift_labels_2d.size(0), device=logits.device)[:, None].expand_as(shift_labels_2d)
            sample = sample.reshape(-1)[valid_full][coord_mask]
            _, cnt = sample.unique_consecutive(return_counts=True)
            st = (cnt.cumsum(0) - cnt)[cnt >= 4]
            if st.numel() > 0:
                idx = st[:, None] + torch.arange(4, device=logits.device)  # [nb, 4] -> x1, y1, x2, y2
                P = probs[idx]  # [nb, 4, n_bins]
                g = targets[idx]  # [nb, 4]
                Fc = P.cumsum(-1)[..., :-1]  # F(t), t = 0 .. n_bins - 2 (cells [t, t + 1))
                t = torch.arange(n_bins - 1, device=logits.device, dtype=probs.dtype)

                def _axis(a, b):
                    Fa, Sb = Fc[:, a], 1 - Fc[:, b]
                    cell = Fa * Sb
                    lo, hi = g[:, a, None], g[:, b, None]
                    ov = (cell * ((t >= lo) & (t < hi))).sum(-1)
                    ln = cell.sum(-1)
                    enc = (hi - lo).squeeze(-1) + (Sb * (t >= hi)).sum(-1) + (Fa * (t < lo)).sum(-1)
                    return ov, ln, enc

                ox, wx, cx = _axis(0, 2)
                oy, wy, cy = _axis(1, 3)
                area = (g[:, 2] - g[:, 0]).clamp(min=1) * (g[:, 3] - g[:, 1]).clamp(min=1)
                inter = ox * oy
                union = area + wx * wy - inter
                enclose = cx * cy
                eiou = inter / (union + 1e-6)
                l_box = -eiou.clamp_min(1e-6).log() + (enclose - union) / (enclose + 1e-6)
                eiou_term = ntl_eiou_weight * l_box.sum() / denom
                eiou_mean = float(eiou.detach().mean())
    else:
        ntl = torch.zeros((), device=logits.device, dtype=logits.dtype)
        mean_wass = ntl

    view_term = outputs.get("round12_aux_sum")
    if view_term is not None:
        view_term = view_term / denom

    if _NTL_DEBUG["n"] < 10 or _NTL_DEBUG["n"] % _NTL_LOG_EVERY == 0:
        n_coord = int(coord_mask.sum())
        msg = (
            f"[NTL] call~{_NTL_DEBUG['n']}: CE={ce.item():.4f}  NTL_term={ntl.item():.5f}  "
            f"lambda*NTL={ntl_weight * ntl.item():.5f}  mean_coord_err={mean_wass.item():.4f}  (coords={n_coord})"
        )
        # box_IoU is the number that says whether the boxes are actually converging, which a
        # falling total loss does not. Diagnostic only — it is computed under no_grad and is not
        # part of the returned loss.
        box_iou, n_boxes = (expected_box_iou(logits_3d, shift_labels_2d, coord_lo, coord_hi)
                            if coord_lo >= 0 else (float("nan"), 0))  # CE_ONLY_NO_COORD_BLOCK (digit arm)
        eiou_v = float(eiou_term) if not torch.is_tensor(eiou_term) else eiou_term.item()
        msg += f"  CDF-IoU: E[IoU]={eiou_mean:.4f} term={eiou_v:.5f}"
        if coord_annot is not None:
            msg += f"  annot records: hit={_ANNOT_STAT['hit']} miss={_ANNOT_STAT['miss']}"
        if digit_soft_sigma > 0:
            msg += f"  digit soft targets: numbers={_DIGIT_STAT['runs']} rows without box key={_DIGIT_STAT['nokey']}"
        box_log_value = box_log_term.item() if torch.is_tensor(box_log_term) else box_log_term
        if ntl_rps_box_only:
            msg += f"  box RPS={ntl.item():.5f}  extra box log score={box_log_value:.5f}"
        total = ce.item() + ntl_weight * ntl.item() + eiou_v + box_log_value
        if view_term is not None:
            total += view_term.item()
            msg += f"  Round 12 view loss={view_term.item():.5f}"
        msg += (
            f"\n[IoU] box_IoU={box_iou:.4f}  boxes={n_boxes}  "
            f"share: CE={ce.item() / total if total else 0:.1%} "
            f"NTL={ntl_weight * ntl.item() / total if total else 0:.1%}"
        )
        logger.info_rank0(msg)
    _NTL_DEBUG["n"] += 1

    loss = ce + ntl_weight * ntl + eiou_term + box_log_term
    return loss if view_term is None else loss + view_term


_NTL_DEBUG = {"n": 0}
# Log the first 10 calls, then every Nth. Set NTL_LOG_EVERY=1 to trace every micro-batch
# when validating a loss change.
_NTL_LOG_EVERY = max(1, int(os.environ.get("NTL_LOG_EVERY", "40")))


def asft_loss_func(
    outputs,
    labels: torch.Tensor,
    ref_logits: torch.Tensor,
    asft_alpha: float = 0.1,
    ignore_index: int = -100,
) -> torch.Tensor:
    logits = outputs.get("logits")
    if logits is None:
        return outputs.get("loss", torch.tensor(0.0))

    logits = logits.float()

    # shift for causal LM
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_ref_logits = ref_logits[..., :-1, :].contiguous()

    vocab_size = shift_logits.size(-1)

    # flatten
    shift_logits = shift_logits.view(-1, vocab_size)
    shift_ref_logits = shift_ref_logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1).to(shift_logits.device)

    return _asft_cross_entropy(
        policy_logits=shift_logits,
        policy_labels=shift_labels,
        ref_logits=shift_ref_logits,
        asft_alpha=asft_alpha,
        ignore_index=ignore_index,
    )


def _asft_cross_entropy(
    policy_logits: torch.Tensor,
    policy_labels: torch.Tensor,
    ref_logits: torch.Tensor,
    asft_alpha: float = 0.1,
    ignore_index: int = -100,
) -> torch.Tensor:
    dft_loss = _dft_cross_entropy(
        policy_logits,
        policy_labels,
        ignore_index=ignore_index,
    )

    kl_loss = _kl_divergence(
        policy_logits,
        ref_logits,
        policy_labels,
        ignore_index=ignore_index,
    )

    return dft_loss + asft_alpha * kl_loss


def _kl_divergence(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    # log p(y|x)
    log_p = F.log_softmax(policy_logits, dim=-1)

    # q(y|x)
    q = F.softmax(ref_logits, dim=-1)

    # token-wise KL
    kl = F.kl_div(
        log_p,
        q,
        reduction="none",
    ).sum(dim=-1)  # [N]

    # mask padding tokens
    mask = (labels != ignore_index).float()

    return (kl * mask).sum() / mask.sum()


def eaft_loss_func(
    outputs: "torch.Tensor",
    labels: "torch.Tensor",
    num_items_in_batch: Optional["torch.Tensor"] = None,
    alpha: float = 1.0,
) -> "torch.Tensor":
    logits = outputs.get("logits")
    if logits is None:
        return outputs.get("loss", torch.tensor(0.0))

    logits = logits.float()
    vocab_size = logits.size(-1)
    labels = torch.nn.functional.pad(labels, (0, 1), value=-100)
    shift_labels = labels[..., 1:].contiguous()
    logits = logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1)
    shift_labels = shift_labels.to(logits.device)

    loss = _eaft_cross_entropy(logits, shift_labels, num_items_in_batch, alpha)
    return loss


def _eaft_cross_entropy(
    source: "torch.Tensor",
    target: "torch.Tensor",
    num_items_in_batch: Optional["torch.Tensor"] = None,
    alpha: float = 1.0,
    ignore_index: int = -100,
) -> "torch.Tensor":
    per_token_loss = torch.nn.functional.cross_entropy(source, target, ignore_index=ignore_index, reduction="none")
    valid_mask = target != ignore_index
    if not valid_mask.any():
        return torch.tensor(0.0, device=source.device, dtype=source.dtype)

    valid_losses = per_token_loss[valid_mask]

    with torch.no_grad():
        source_detached = source[valid_mask].detach()

        topk_val, _ = torch.topk(source_detached, k=20, dim=-1)
        logsumexp_topk = torch.logsumexp(topk_val, dim=-1, keepdim=True)
        log_probs_topk = topk_val - logsumexp_topk
        probs_topk = torch.exp(log_probs_topk)
        entropy_approx = -(probs_topk * log_probs_topk).sum(dim=-1)

        entropy_term = entropy_approx / 3.0
        adaptive_weight = torch.pow(entropy_term, alpha)

    weighted_losses = valid_losses * adaptive_weight

    if num_items_in_batch is not None:
        total_loss = weighted_losses.sum()
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(total_loss.device)
        loss = total_loss / num_items_in_batch
    else:
        loss = weighted_losses.mean()

    return loss


def nested_detach(
    tensors: Union["torch.Tensor", list["torch.Tensor"], tuple["torch.Tensor"], dict[str, "torch.Tensor"]],
    clone: bool = False,
):
    r"""Detach `tensors` (even if it's a nested list/tuple/dict of tensors)."""
    if isinstance(tensors, (list, tuple)):
        return type(tensors)(nested_detach(t, clone=clone) for t in tensors)
    elif isinstance(tensors, Mapping):
        return type(tensors)({k: nested_detach(t, clone=clone) for k, t in tensors.items()})

    if isinstance(tensors, torch.Tensor):
        if clone:
            return tensors.detach().clone()
        else:
            return tensors.detach()
    else:
        return tensors


def get_swanlab_callback(finetuning_args: "FinetuningArguments") -> "TrainerCallback":
    r"""Get the callback for logging to SwanLab."""
    import swanlab  # type: ignore
    from swanlab.integration.transformers import SwanLabCallback  # type: ignore

    if finetuning_args.swanlab_api_key is not None:
        swanlab.login(api_key=finetuning_args.swanlab_api_key)

    if finetuning_args.swanlab_lark_webhook_url is not None:
        from swanlab.plugin.notification import LarkCallback  # type: ignore

        lark_callback = LarkCallback(
            webhook_url=finetuning_args.swanlab_lark_webhook_url,
            secret=finetuning_args.swanlab_lark_secret,
        )
        swanlab.register_callbacks([lark_callback])

    class SwanLabCallbackExtension(SwanLabCallback):
        def setup(self, args: "TrainingArguments", state: "TrainerState", model: "PreTrainedModel", **kwargs):
            if not state.is_world_process_zero:
                return

            super().setup(args, state, model, **kwargs)
            try:
                if hasattr(self, "_swanlab"):
                    swanlab_public_config = self._swanlab.get_run().public.json()
                else:  # swanlab <= 0.4.9
                    swanlab_public_config = self._experiment.get_run().public.json()
            except Exception:
                swanlab_public_config = {}

            with open(os.path.join(args.output_dir, SWANLAB_CONFIG), "w") as f:
                f.write(json.dumps(swanlab_public_config, indent=2))

    swanlab_callback = SwanLabCallbackExtension(
        project=finetuning_args.swanlab_project,
        workspace=finetuning_args.swanlab_workspace,
        experiment_name=finetuning_args.swanlab_run_name,
        mode=finetuning_args.swanlab_mode,
        config={"Framework": "🦙LlamaFactory"},
        logdir=finetuning_args.swanlab_logdir,
        tags=["🦙LlamaFactory"],
    )
    return swanlab_callback


def get_placement_group(num_workers: int) -> tuple["PlacementGroup", dict[str, int]]:
    r"""Get the Ray placement group for distributed training."""
    bundle = {"CPU": 10}
    device_name = get_device_name().upper()
    if device_name != "CPU":
        bundle[device_name] = 1
    bundles = [bundle for _ in range(num_workers)]
    pg = placement_group(bundles, strategy="PACK")

    return pg, bundle


def get_ray_remote_config_for_worker(
    placement_group: "PlacementGroup",
    bundle_idx: int,
    rank: int,
    world_size: int,
    master_addr: str,
    master_port: str,
    env: dict[str, str] = None,
) -> dict[str, Any]:
    r"""Get the remote config for a Ray worker."""
    env_vars = {
        "RANK": str(rank),
        "WORLD_SIZE": str(world_size),
        "MASTER_ADDR": master_addr,
        "MASTER_PORT": master_port,
        "TORCHELASTIC_USE_AGENT_STORE": "False",
    }
    env.update(env_vars)

    remote_config = {
        "scheduling_strategy": PlacementGroupSchedulingStrategy(
            placement_group=placement_group,
            placement_group_bundle_index=bundle_idx,
        ),
        "runtime_env": {"env_vars": env},
        "num_cpus": 10,
    }

    device_name = get_device_name()
    if device_name == "gpu":
        remote_config["num_gpus"] = 1
    elif device_name == "npu":
        remote_config["resources"] = {"NPU": 1}

    return remote_config


def get_ray_head_node_ip() -> str:
    r"""Get the IP address of the Ray head node."""
    head_ip = next(node["node_ip"] for node in list_nodes() if node.get("is_head_node", False))
    return head_ip


def sort_placement_group_by_node_ip(placement_group: "PlacementGroup", master_addr: str = None) -> list[int]:
    r"""Sort the placement group bundles by their node IP addresses."""

    @ray.remote
    def _get_node_ip():
        return ray.util.get_node_ip_address().strip("[]")

    tasks = []
    for bundle_idx in range(placement_group.bundle_count):
        task = _get_node_ip.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=placement_group,
                placement_group_bundle_index=bundle_idx,
            ),
        ).remote()
        tasks.append(task)

    bundle_ips = ray.get(tasks)
    bundle_node_ip_list = list(enumerate(bundle_ips))

    sorted_bundle_node_ip_list = sorted(bundle_node_ip_list, key=lambda x: x[1])
    sorted_bundle_indices = [item[0] for item in sorted_bundle_node_ip_list]

    if master_addr is not None:
        preferred_indices = [idx for idx, ip in bundle_node_ip_list if ip == master_addr]
        if preferred_indices:
            remaining = [i for i in sorted_bundle_indices if i not in preferred_indices]
            sorted_bundle_indices = preferred_indices + remaining

    return sorted_bundle_indices
