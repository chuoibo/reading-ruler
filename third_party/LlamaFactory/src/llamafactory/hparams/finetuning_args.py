# Copyright 2025 the LlamaFactory team.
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

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class FreezeArguments:
    r"""Arguments pertaining to the freeze (partial-parameter) training."""

    freeze_trainable_layers: int = field(
        default=2,
        metadata={
            "help": (
                "The number of trainable layers for freeze (partial-parameter) fine-tuning. "
                "Positive numbers mean the last n layers are set as trainable, "
                "negative numbers mean the first n layers are set as trainable."
            )
        },
    )
    freeze_trainable_modules: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of trainable modules for freeze (partial-parameter) fine-tuning. "
                "Use commas to separate multiple modules. "
                "Use `all` to specify all the available modules."
            )
        },
    )
    freeze_extra_modules: str | None = field(
        default=None,
        metadata={
            "help": (
                "Name(s) of modules apart from hidden layers to be set as trainable "
                "for freeze (partial-parameter) fine-tuning. "
                "Use commas to separate multiple modules."
            )
        },
    )


@dataclass
class LoraArguments:
    r"""Arguments pertaining to the LoRA training."""

    additional_target: str | None = field(
        default=None,
        metadata={
            "help": (
                "Name(s) of modules apart from LoRA layers to be set as trainable "
                "and saved in the final checkpoint. "
                "Use commas to separate multiple modules."
            )
        },
    )
    lora_alpha: int | None = field(
        default=None,
        metadata={"help": "The scale factor for LoRA fine-tuning (default: lora_rank * 2)."},
    )
    lora_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout rate for the LoRA fine-tuning."},
    )
    lora_rank: int = field(
        default=8,
        metadata={"help": "The intrinsic dimension for LoRA fine-tuning."},
    )
    lora_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of target modules to apply LoRA. "
                "Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    loraplus_lr_ratio: float | None = field(
        default=None,
        metadata={"help": "LoRA plus learning rate ratio (lr_B / lr_A)."},
    )
    loraplus_lr_embedding: float = field(
        default=1e-6,
        metadata={"help": "LoRA plus learning rate for lora embedding layers."},
    )
    use_rslora: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the rank stabilization scaling factor for LoRA layer."},
    )
    use_dora: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the weight-decomposed lora method (DoRA)."},
    )
    pissa_init: bool = field(
        default=False,
        metadata={"help": "Whether or not to initialize a PiSSA adapter."},
    )
    pissa_iter: int = field(
        default=16,
        metadata={"help": "The number of iteration steps performed by FSVD in PiSSA. Use -1 to disable it."},
    )
    pissa_convert: bool = field(
        default=False,
        metadata={"help": "Whether or not to convert the PiSSA adapter to a normal LoRA adapter."},
    )
    create_new_adapter: bool = field(
        default=False,
        metadata={"help": "Whether or not to create a new adapter with randomly initialized weight."},
    )


@dataclass
class OFTArguments:
    r"""Arguments pertaining to the OFT training."""

    additional_target: str | None = field(
        default=None,
        metadata={
            "help": (
                "Name(s) of modules apart from LoRA layers to be set as trainable "
                "and saved in the final checkpoint. "
                "Use commas to separate multiple modules."
            )
        },
    )
    module_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout rate for the OFT fine-tuning."},
    )
    oft_rank: int = field(
        default=0,
        metadata={"help": "The intrinsic dimension for OFT fine-tuning."},
    )
    oft_block_size: int = field(
        default=32,
        metadata={"help": "The intrinsic dimension for OFT fine-tuning."},
    )
    oft_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of target modules to apply OFT. "
                "Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    create_new_adapter: bool = field(
        default=False,
        metadata={"help": "Whether or not to create a new adapter with randomly initialized weight."},
    )


@dataclass
class RLHFArguments:
    r"""Arguments pertaining to the PPO, DPO and KTO training."""

    pref_beta: float = field(
        default=0.1,
        metadata={"help": "The beta parameter in the preference loss."},
    )
    pref_ftx: float = field(
        default=0.0,
        metadata={"help": "The supervised fine-tuning loss coefficient in DPO training."},
    )
    pref_bco_weight: float = field(
        default=0.0,
        metadata={"help": "The Binary Classifier Optimization coefficient in DPO training."},
    )
    pref_loss: Literal["sigmoid", "hinge", "ipo", "kto_pair", "orpo", "simpo"] = field(
        default="sigmoid",
        metadata={"help": "The type of DPO loss to use."},
    )
    dpo_label_smoothing: float = field(
        default=0.0,
        metadata={"help": "The robust DPO label smoothing parameter in cDPO that should be between 0 and 0.5."},
    )
    kto_chosen_weight: float = field(
        default=1.0,
        metadata={"help": "The weight factor of the desirable losses in KTO training."},
    )
    kto_rejected_weight: float = field(
        default=1.0,
        metadata={"help": "The weight factor of the undesirable losses in KTO training."},
    )
    simpo_gamma: float = field(
        default=0.5,
        metadata={"help": "The target reward margin term in SimPO loss."},
    )
    ppo_buffer_size: int = field(
        default=1,
        metadata={"help": "The number of mini-batches to make experience buffer in a PPO optimization step."},
    )
    ppo_epochs: int = field(
        default=4,
        metadata={"help": "The number of epochs to perform in a PPO optimization step."},
    )
    ppo_score_norm: bool = field(
        default=False,
        metadata={"help": "Use score normalization in PPO training."},
    )
    ppo_target: float = field(
        default=6.0,
        metadata={"help": "Target KL value for adaptive KL control in PPO training."},
    )
    ppo_whiten_rewards: bool = field(
        default=False,
        metadata={"help": "Whiten the rewards before compute advantages in PPO training."},
    )
    ref_model: str | None = field(
        default=None,
        metadata={"help": "Path to the reference model used for the PPO or DPO training."},
    )
    ref_model_adapters: str | None = field(
        default=None,
        metadata={"help": "Path to the adapters of the reference model."},
    )
    ref_model_quantization_bit: int | None = field(
        default=None,
        metadata={"help": "The number of bits to quantize the reference model."},
    )
    reward_model: str | None = field(
        default=None,
        metadata={"help": "Path to the reward model used for the PPO training."},
    )
    reward_model_adapters: str | None = field(
        default=None,
        metadata={"help": "Path to the adapters of the reward model."},
    )
    reward_model_quantization_bit: int | None = field(
        default=None,
        metadata={"help": "The number of bits to quantize the reward model."},
    )
    reward_model_type: Literal["lora", "full", "api"] = field(
        default="lora",
        metadata={"help": "The type of the reward model in PPO training. Lora model only supports lora training."},
    )
    ld_alpha: float | None = field(
        default=None,
        metadata={
            "help": (
                "Alpha parameter from the LD-DPO paper, which controls the weighting of"
                " the verbose token log-probabilities in responses."
            )
        },
    )


@dataclass
class GaloreArguments:
    r"""Arguments pertaining to the GaLore algorithm."""

    use_galore: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the gradient low-Rank projection (GaLore)."},
    )
    galore_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of modules to apply GaLore. Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    galore_rank: int = field(
        default=16,
        metadata={"help": "The rank of GaLore gradients."},
    )
    galore_update_interval: int = field(
        default=200,
        metadata={"help": "Number of steps to update the GaLore projection."},
    )
    galore_scale: float = field(
        default=2.0,
        metadata={"help": "GaLore scaling coefficient."},
    )
    galore_proj_type: Literal["std", "reverse_std", "right", "left", "full"] = field(
        default="std",
        metadata={"help": "Type of GaLore projection."},
    )
    galore_layerwise: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable layer-wise update to further save memory."},
    )


@dataclass
class ApolloArguments:
    r"""Arguments pertaining to the APOLLO algorithm."""

    use_apollo: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the APOLLO optimizer."},
    )
    apollo_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of modules to apply APOLLO. Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    apollo_rank: int = field(
        default=16,
        metadata={"help": "The rank of APOLLO gradients."},
    )
    apollo_update_interval: int = field(
        default=200,
        metadata={"help": "Number of steps to update the APOLLO projection."},
    )
    apollo_scale: float = field(
        default=32.0,
        metadata={"help": "APOLLO scaling coefficient."},
    )
    apollo_proj: Literal["svd", "random"] = field(
        default="random",
        metadata={"help": "Type of APOLLO low-rank projection algorithm (svd or random)."},
    )
    apollo_proj_type: Literal["std", "right", "left"] = field(
        default="std",
        metadata={"help": "Type of APOLLO projection."},
    )
    apollo_scale_type: Literal["channel", "tensor"] = field(
        default="channel",
        metadata={"help": "Type of APOLLO scaling (channel or tensor)."},
    )
    apollo_layerwise: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable layer-wise update to further save memory."},
    )
    apollo_scale_front: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the norm-growth limiter in front of gradient scaling."},
    )


@dataclass
class BAdamArgument:
    r"""Arguments pertaining to the BAdam optimizer."""

    use_badam: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the BAdam optimizer."},
    )
    badam_mode: Literal["layer", "ratio"] = field(
        default="layer",
        metadata={"help": "Whether to use layer-wise or ratio-wise BAdam optimizer."},
    )
    badam_start_block: int | None = field(
        default=None,
        metadata={"help": "The starting block index for layer-wise BAdam."},
    )
    badam_switch_mode: Literal["ascending", "descending", "random", "fixed"] | None = field(
        default="ascending",
        metadata={"help": "the strategy of picking block to update for layer-wise BAdam."},
    )
    badam_switch_interval: int | None = field(
        default=50,
        metadata={
            "help": "Number of steps to update the block for layer-wise BAdam. Use -1 to disable the block update."
        },
    )
    badam_update_ratio: float = field(
        default=0.05,
        metadata={"help": "The ratio of the update for ratio-wise BAdam."},
    )
    badam_mask_mode: Literal["adjacent", "scatter"] = field(
        default="adjacent",
        metadata={
            "help": (
                "The mode of the mask for BAdam optimizer. "
                "`adjacent` means that the trainable parameters are adjacent to each other, "
                "`scatter` means that trainable parameters are randomly choosed from the weight."
            )
        },
    )
    badam_verbose: int = field(
        default=0,
        metadata={
            "help": (
                "The verbosity level of BAdam optimizer. "
                "0 for no print, 1 for print the block prefix, 2 for print trainable parameters."
            )
        },
    )


@dataclass
class SwanLabArguments:
    use_swanlab: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the SwanLab (an experiment tracking and visualization tool)."},
    )
    swanlab_project: str | None = field(
        default="llamafactory",
        metadata={"help": "The project name in SwanLab."},
    )
    swanlab_workspace: str | None = field(
        default=None,
        metadata={"help": "The workspace name in SwanLab."},
    )
    swanlab_run_name: str | None = field(
        default=None,
        metadata={"help": "The experiment name in SwanLab."},
    )
    swanlab_mode: Literal["cloud", "local"] = field(
        default="cloud",
        metadata={"help": "The mode of SwanLab."},
    )
    swanlab_api_key: str | None = field(
        default=None,
        metadata={"help": "The API key for SwanLab."},
    )
    swanlab_logdir: str | None = field(
        default=None,
        metadata={"help": "The log directory for SwanLab."},
    )
    swanlab_lark_webhook_url: str | None = field(
        default=None,
        metadata={"help": "The Lark(飞书) webhook URL for SwanLab."},
    )
    swanlab_lark_secret: str | None = field(
        default=None,
        metadata={"help": "The Lark(飞书) secret for SwanLab."},
    )


@dataclass
class FinetuningArguments(
    SwanLabArguments,
    BAdamArgument,
    ApolloArguments,
    GaloreArguments,
    RLHFArguments,
    LoraArguments,
    OFTArguments,
    FreezeArguments,
):
    r"""Arguments pertaining to which techniques we are going to fine-tuning with."""

    pure_bf16: bool = field(
        default=False,
        metadata={"help": "Whether or not to train model in purely bf16 precision (without AMP)."},
    )
    stage: Literal["pt", "sft", "rm", "ppo", "dpo", "kto"] = field(
        default="sft",
        metadata={"help": "Which stage will be performed in training."},
    )
    finetuning_type: Literal["lora", "oft", "freeze", "full"] = field(
        default="lora",
        metadata={"help": "Which fine-tuning method to use."},
    )
    use_llama_pro: bool = field(
        default=False,
        metadata={"help": "Whether or not to make only the parameters in the expanded blocks trainable."},
    )
    use_adam_mini: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the Adam-mini optimizer."},
    )
    use_mca: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether or not to use MCA (Megatron Core Adapter) training. "
                "Controlled by USE_MCA environment variable."
            )
        },
    )
    use_hyper_parallel: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether or not to use HyperParallel distributed training backend (FSDP/TP). "
                "Only supported for the 'sft' stage with full fine-tuning."
            )
        },
    )
    hyper_parallel_args: str | None = field(
        default=None,
        metadata={
            "help": (
                "Path to a JSON file containing HyperParallel strategy arguments "
                "(e.g., tp_size, param_dtype). Used when use_hyper_parallel=True."
            )
        },
    )
    use_muon: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the Muon optimizer."},
    )
    use_dft_loss: bool = field(
        default=False,
        metadata={"help": "Whether to use the DFT loss."},
    )
    use_asft_loss: bool = field(
        default=False,
        metadata={"help": "Whether to use the ASFT loss."},
    )
    asft_alpha: float = field(
        default=0.1,
        metadata={"help": "The alpha parameter for ASFT loss to control the power of adaptive weight."},
    )
    use_eaft_loss: bool = field(
        default=False,
        metadata={"help": "Whether to use the EAFT loss."},
    )
    eaft_alpha: float = field(
        default=1.0,
        metadata={"help": "The alpha parameter for EAFT loss to control the power of adaptive weight."},
    )
    use_ntl_loss: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to add the Number Token Loss (NTL) auxiliary term on quantized "
                "coordinate tokens. Requires a contiguous token block <coord_0>..<coord_1000>."
            )
        },
    )
    coord_soft_sigma: float = field(
        default=0.0,
        metadata={
            "help": (
                "If > 0 (requires use_ntl_loss), replace the one-hot CE on coordinate tokens by CE to a Gaussian "
                "target of this width in bins (annotator-noise-aware labels, ~4-6/1000 measured between agreeing "
                "VizWiz workers). 0 = off (byte-identical to the plain CE+NTL recipe)."
            )
        },
    )
    ntl_target_sigma: float = field(
        default=0.0,
        metadata={"help": "NTL variant: W1 to a Gaussian target of this width in bins (0 = point mass, original NTL)."},
    )
    ntl_rps: bool = field(
        default=False,
        metadata={"help": "NTL variant: squared CDF gap (ranked probability score) instead of W1."},
    )
    ntl_rps_box_only: bool = field(
        default=False, metadata={"help": "Score the four box edges against the coordinate CE target with RPS."}
    )
    ntl_box_rign_weight: float = field(
        default=0.0, metadata={"help": "Additional mean Bernoulli log score across box-edge thresholds."}
    )
    ntl_x1_window_weight: float = field(
        default=0.0, metadata={"help": "Additional log score of x1 after uniform integer noise on [-10, 10]."}
    )
    ntl_scale_ref: float = field(
        default=0.0,
        metadata={"help": "NTL variant: weight each coordinate by ref/side of its target box axis (0 = off)."},
    )
    ntl_eiou_weight: float = field(
        default=0.0,
        metadata={"help": "CDF-IoU: weight of -log E[IoU] + GIoU penalty computed exactly from the coord CDFs (0 = off)."},
    )
    coord_noise_sigma: float = field(
        default=0.0,
        metadata={"help": "Noise-channel CE on coord tokens: -log sum_j p(j) K_sigma(y|j) (0 = off)."},
    )
    ntl_pyramid: float = field(
        default=0.0,
        metadata={"help": "Weight of extra CE on coord mass pooled into 4/16/64-bin blocks (0 = off)."},
    )
    coord_grid_weight: float = field(
        default=0.0,
        metadata={
            "help": (
                "Weight of the grid log-score (0 = off): extra CE on the coord mass projected onto nodes every "
                "coord_grid_step bins with a triangular kernel, against the target projected the same way "
                "(DFL-style two-node target). Interior targets only."
            )
        },
    )
    coord_grid_step: int = field(
        default=10,
        metadata={"help": "Node spacing (bins) of the grid log-score."},
    )
    coord_grid_box_only: bool = field(
        default=False,
        metadata={
            "help": (
                "Apply the grid log-score only to the first four coordinate targets of each sample (the box), not to "
                "the click points that follow (71% of the eligible positions in the screen data)."
            )
        },
    )
    lora_freeze_steps: int = field(
        default=0,
        metadata={
            "help": (
                "LP-FT for new tokens (0 = off): for the first N optimizer steps every LoRA gradient is zeroed, so only "
                "the trainable coordinate-token rows learn to read the PRETRAINED features; LoRA joins afterwards. "
                "Kumar et al. 2022: fine-tuning with a freshly initialised head distorts pretrained features."
            )
        },
    )
    coord_annot_file: str | None = field(
        default=None,
        metadata={
            "help": (
                "Annotator-aware ruler targets (requires use_ntl_loss): JSON built by ruler_grounding/data/annot_sidecar.py "
                "with, per training record, the per-edge gap between the two annotators and their IoU. Box edges get a "
                "Gaussian target whose width follows that gap; see coord_annot_* and ntl_loss_func."
            )
        },
    )
    coord_annot_sigma0: float = field(
        default=2.0,
        metadata={"help": "Base width (bins) of the annotator-aware target: the annotation canvas quantum."},
    )
    coord_annot_kappa: float = field(
        default=0.75,
        metadata={"help": "Width per bin of annotator gap: sigma = min(sqrt(sigma0^2 + (kappa * gap)^2), sigma_max)."},
    )
    coord_annot_sigma_max: float = field(
        default=12.0,
        metadata={"help": "Cap (bins) on the annotator-aware target width."},
    )
    coord_annot_beta: float = field(
        default=0.0,
        metadata={
            "help": (
                "Mass given to the other annotator's edge when the two annotators chose different regions (IoU < 0.5); "
                "0 = official edge only."
            )
        },
    )
    coord_annot_point_sigma: float = field(
        default=5.0,
        metadata={"help": "Target width (bins) for click-point coordinates under coord_annot_file (0 = one-hot)."},
    )
    coord_soft_frame: int = field(
        default=-1,
        metadata={
            "help": (
                "With coord_soft_sigma: labels within this many ticks of the image frame (0 or 1000) keep a one-hot "
                "target; only interior labels get the Gaussian width. -1 = off (every coordinate gets coord_soft_sigma)."
            )
        },
    )
    coord_soft_shape: str = field(
        default="gauss",
        metadata={
            "help": (
                "Shape of the soft coordinate target (coord_soft_sigma or digit_soft_sigma): 'gauss' = exp(-d^2 / 2 s^2), "
                "'laplace' = exp(-|d| / s), the shape of the measured inter-annotator edge gap."
            )
        },
    )
    coord_read_digits: bool = field(
        default=False,
        metadata={
            "help": (
                "Ruler head on a digit reader: the data are DIGIT strings, but the position that predicts the first digit "
                "of a coordinate number is trained to emit <coord_v> (with the coordinate loss options), the remaining "
                "digits are not supervised. Decode with eval_arm.py --ruler-digits (the ruler decides, the digits of the "
                "decision are written into the sequence). Needs the coordinate token block (not CE_ONLY_NO_COORD_BLOCK)."
            )
        },
    )
    coord_fourier_reader: bool = field(
        default=False,
        metadata={
            "help": (
                "Value reader on the INPUT side of the coordinate tokens: embed(<coord_k>) = row_k + scale * W phi(k), "
                "phi = Fourier features of k (train/coord_reader.py), W zero-initialised and trained; output rows are "
                "untouched. Saved as coord_reader.pt next to the adapter; decode with eval_arm.py --coord-reader <file>."
            )
        },
    )
    coord_reader_scale: float = field(
        default=0.01,
        metadata={"help": "Output scale of the coordinate value reader (with Adam, bounds its per-step change)."},
    )
    coord_fourier_out_head: bool = field(
        default=False,
        metadata={
            "help": (
                "Value-structured term on the OUTPUT side of the coordinate tokens: logit(<coord_k>) += "
                "h . (scale * W phi(k)), phi = Fourier features of k, W zero-initialised (train/coord_reader.py, "
                "CoordFourierOutHead). Saved as coord_out_head.pt next to the adapter."
            )
        },
    )
    coord_out_head_scale: float = field(
        default=0.01,
        metadata={"help": "Scale of the coordinate output head term (with Adam, bounds its per-step change)."},
    )
    coord_box_mtp_weight: float = field(
        default=0.0,
        metadata={"help": "Round 12 dual SFT: three train-only future-edge classifiers on the state before x1."},
    )
    coord_view_kl_weight: float = field(
        default=0.0,
        metadata={"help": "Round 12 dual SFT: detached decimal-to-ruler KL on 11 hundred-tick bins at x1."},
    )
    coord_nested_head: bool = field(
        default=False,
        metadata={
            "help": (
                "Coarse-conditioned residual on the coordinate logits: k = 10c + f, logit(<coord_k>) += "
                "scale * w_f . tanh(U rms(h) + E_c), w zero-initialised (train/coord_reader.py, CoordNestedOutHead). "
                "Saved as coord_nested_head.pt next to the adapter; decode with eval_arm.py --coord-nested-head <file>."
            )
        },
    )
    coord_nested_rank: int = field(default=128, metadata={"help": "Width of the nested head's hidden layer."})
    coord_nested_scale: float = field(default=1.0, metadata={"help": "Output scale of the nested head."})
    coord_text_mask: bool = field(
        default=False,
        metadata={
            "help": (
                "At positions whose target is NOT a coordinate token, remove the coordinate block from the softmax "
                "(the 1,001 new rows neither compete with the text nor receive push-away gradients there). Decode with "
                "eval_arm.py --coord-grammar (coordinate tokens allowed only in coordinate slots)."
            )
        },
    )
    coord_ce_block_only: bool = field(
        default=False,
        metadata={
            "help": (
                "At coordinate positions use cross-entropy only on the mass of the whole coordinate block (that a "
                "coordinate comes here), not on the target bin; the value is trained by the number token loss alone "
                "(set ntl_loss_weight). Other positions keep ordinary cross-entropy."
            )
        },
    )
    digit_soft_sigma: float = field(
        default=0.0,
        metadata={
            "help": (
                "Digit-arm control (requires use_ntl_loss and CE_ONLY_NO_COORD_BLOCK=1): if > 0, every coordinate number "
                "after the box key gets a Gaussian target of this width over VALUES, written on its digit string by the "
                "chain rule (same target as coord_soft_sigma on the coordinate tokens). 0 = one-hot CE."
            )
        },
    )
    digit_soft_with_coord: bool = field(
        default=False,
        metadata={
            "help": (
                "Dual soft targets: allow digit_soft_sigma together with the coordinate-token block. A record whose "
                "labels hold no coordinate token (the digit view of a Dual run) gets the digit-tree soft target; a "
                "token record keeps coord_soft_sigma."
            )
        },
    )
    coord_row_lr_scale: float = field(
        default=1.0,
        metadata={
            "help": (
                "Learning-rate multiplier for the trainable new-token rows (PEFT trainable tokens) only; 1 = the same "
                "rate as the adapter. Needs COORD_TRAINABLE_TOKENS."
            )
        },
    )
    coord_row_smooth_sigma: float = field(
        default=0.0,
        metadata={
            "help": (
                "Kernel-tied coordinate rows (0 = off): the gradient of the trainable coordinate-token rows is smoothed "
                "along the bin axis with a row-normalised Gaussian of this width (in bins), so a target at bin y also "
                "teaches bins y +- few. Needs COORD_TRAINABLE_TOKENS (PEFT trainable tokens)."
            )
        },
    )
    ntl_loss_weight: float = field(
        default=1.0,
        metadata={
            "help": (
                "Weight lambda of the NTL term added to cross-entropy (total = CE + lambda * NTL). "
                "NTL is the mean per-coordinate normalized error (O(1), same scale as per-token CE), "
                "so lambda ~ 1 is a balanced start; sweep 0.5/1/2 on val mIoU."
            )
        },
    )
    ntl_coord_token_prefix: str = field(
        default="<coord_",
        metadata={"help": "Prefix of the quantized coordinate tokens; ids <prefix>0..<prefix>1000 must be contiguous."},
    )
    train_only_new_token_embeddings: bool = field(
        default=False,
        metadata={
            "help": (
                "When resize_vocab is on, restrict embedding gradients to the new coordinate token "
                "rows only (freezes all original rows) to prevent forgetting of the language/reasoning "
                "distribution. Requires the <coord_0>..<coord_1000> block."
            )
        },
    )
    freeze_vision_tower: bool = field(
        default=True,
        metadata={"help": "Whether ot not to freeze the vision tower in MLLM training."},
    )
    freeze_multi_modal_projector: bool = field(
        default=True,
        metadata={"help": "Whether or not to freeze the multi modal projector in MLLM training."},
    )
    freeze_language_model: bool = field(
        default=False,
        metadata={"help": "Whether or not to freeze the language model in MLLM training."},
    )
    compute_accuracy: bool = field(
        default=False,
        metadata={"help": "Whether or not to compute the token-level accuracy at evaluation."},
    )
    disable_shuffling: bool = field(
        default=False,
        metadata={"help": "Whether or not to disable the shuffling of the training set."},
    )
    early_stopping_steps: int | None = field(
        default=None,
        metadata={"help": "Number of steps to stop training if the `metric_for_best_model` does not improve."},
    )
    plot_loss: bool = field(
        default=False,
        metadata={"help": "Whether or not to save the training loss curves."},
    )
    include_effective_tokens_per_second: bool = field(
        default=False,
        metadata={"help": "Whether or not to compute effective tokens per second."},
    )

    def __post_init__(self):
        def split_arg(arg):
            if isinstance(arg, str):
                return [item.strip() for item in arg.split(",")]
            return arg

        self.freeze_trainable_modules: list[str] = split_arg(self.freeze_trainable_modules)
        self.freeze_extra_modules: list[str] | None = split_arg(self.freeze_extra_modules)
        self.lora_alpha: int = self.lora_alpha or self.lora_rank * 2
        self.lora_target: list[str] = split_arg(self.lora_target)
        self.oft_target: list[str] = split_arg(self.oft_target)
        self.additional_target: list[str] | None = split_arg(self.additional_target)
        self.galore_target: list[str] = split_arg(self.galore_target)
        self.apollo_target: list[str] = split_arg(self.apollo_target)
        self.use_ref_model = self.stage == "dpo" and self.pref_loss not in ["orpo", "simpo"]

        assert self.finetuning_type in ["lora", "oft", "freeze", "full"], "Invalid fine-tuning method."
        assert self.ref_model_quantization_bit in [None, 8, 4], "We only accept 4-bit or 8-bit quantization."
        assert self.reward_model_quantization_bit in [None, 8, 4], "We only accept 4-bit or 8-bit quantization."

        if self.stage == "ppo" and self.reward_model is None:
            raise ValueError("`reward_model` is necessary for PPO training.")

        if self.stage == "ppo" and self.reward_model_type == "lora" and self.finetuning_type != "lora":
            raise ValueError("`reward_model_type` cannot be lora for Freeze/Full PPO training.")

        if self.stage == "ppo" and self.reward_model_type == "oft" and self.finetuning_type != "oft":
            raise ValueError("`reward_model_type` cannot be oft for Freeze/Full PPO training.")

        if self.stage == "dpo" and self.pref_loss != "sigmoid" and self.dpo_label_smoothing > 1e-6:
            raise ValueError("`dpo_label_smoothing` is only valid for sigmoid loss function.")

        if self.use_llama_pro and self.finetuning_type == "full":
            raise ValueError("`use_llama_pro` is only valid for Freeze or LoRA training.")

        if self.finetuning_type == "lora" and (self.use_galore or self.use_apollo or self.use_badam):
            raise ValueError("Cannot use LoRA with GaLore, APOLLO or BAdam together.")

        if int(self.use_galore) + int(self.use_apollo) + (self.use_badam) > 1:
            raise ValueError("Cannot use GaLore, APOLLO or BAdam together.")

        if self.pissa_init and (self.stage in ["ppo", "kto"] or self.use_ref_model):
            raise ValueError("Cannot use PiSSA for current training stage.")

        if self.finetuning_type != "lora":
            if self.loraplus_lr_ratio is not None:
                raise ValueError("`loraplus_lr_ratio` is only valid for LoRA training.")

            if self.use_rslora:
                raise ValueError("`use_rslora` is only valid for LoRA training.")

            if self.use_dora:
                raise ValueError("`use_dora` is only valid for LoRA training.")

            if self.pissa_init:
                raise ValueError("`pissa_init` is only valid for LoRA training.")

    def to_dict(self) -> dict[str, Any]:
        args = asdict(self)
        args = {k: f"<{k.upper()}>" if k.endswith("api_key") else v for k, v in args.items()}
        return args
