# Vendored LlamaFactory (modified)

This directory holds a modified copy of LlamaFactory.

- Upstream: https://github.com/hiyouga/LLaMA-Factory
- Base commit: `468723c5d9439805aa30bc3cfa9dd2034453b30f` (2026-05-01), package version `0.9.5.dev0`
- License: Apache License 2.0 (see `LICENSE` in this directory). The modifications listed below are distributed
  under the same license.
- Only `src/`, `pyproject.toml`, `requirements/`, `MANIFEST.in`, `README.md` and `LICENSE` are vendored. Upstream
  examples, tests, data, Docker files and scripts are left out.

The complete set of changes against the base commit is in `PATCH_vs_upstream.diff` (12 modified files, 2 added
files). Comments and help strings were edited only to remove references to internal notes; code is unchanged from
the version that produced the paper's numbers.

## Modified files

All paths are relative to `src/llamafactory/`.

| File | Change |
|---|---|
| `hparams/finetuning_args.py` | New SFT options for coordinate tokens. Loss: `use_ntl_loss`, `ntl_loss_weight`, `ntl_coord_token_prefix` (number token loss, NTL, on the coordinate block) and its variants `ntl_target_sigma`, `ntl_rps`, `ntl_rps_box_only`, `ntl_box_rign_weight`, `ntl_x1_window_weight`, `ntl_scale_ref`, `ntl_eiou_weight` (expected-IoU term), `ntl_pyramid`; targets: `coord_soft_sigma` (discretised Gaussian target over the 1,001 coordinate tokens), `coord_soft_frame`, `coord_soft_shape`, `coord_noise_sigma`, `coord_annot_file` with `coord_annot_sigma0`, `coord_annot_kappa`, `coord_annot_sigma_max`, `coord_annot_beta`, `coord_annot_point_sigma` (annotator-scaled target), `digit_soft_sigma` and `digit_soft_with_coord` (Gaussian target carried down the digit tree for digit strings); heads and inputs: `coord_fourier_reader`, `coord_reader_scale`, `coord_fourier_out_head`, `coord_out_head_scale`, `coord_nested_head`, `coord_nested_rank`, `coord_nested_scale`, `coord_box_mtp_weight`, `coord_view_kl_weight`, `coord_read_digits`; masks and schedules: `coord_text_mask`, `coord_ce_block_only`, `coord_grid_weight`, `coord_grid_step`, `coord_grid_box_only`, `coord_row_lr_scale`, `coord_row_smooth_sigma`, `lora_freeze_steps`, `train_only_new_token_embeddings`. Every option defaults to off. |
| `hparams/model_args.py` | `init_special_tokens` accepts `gaussian_init`, `desc_init_ordinal` (description init plus a small sinusoidal component of the token's value, so that rows sharing digits do not collide) and `file_init` (rows read from a file); new `init_special_tokens_sigma` and `init_special_tokens_file`. |
| `model/model_utils/embedding.py` | New-token rows are resolved by token id instead of tail offset (Qwen ships a pre-padded vocabulary, so a resize can create fewer rows than new tokens); description embeddings are averaged from a snapshot of the pre-resize rows; implementations of `gaussian_init`, `desc_init_ordinal` and `file_init`. |
| `model/patcher.py` | Exposes a top-level `vocab_size` on multimodal configs that keep it under `text_config` (Qwen3.5), so that PEFT can save adapters after `resize_vocab`; passes the new init options to the embedding code. |
| `model/adapter.py` | Environment variable `COORD_TRAINABLE_TOKENS=lo,hi`: only the coordinate rows `lo..hi` of the shared input/output embedding are trained, through PEFT `trainable_token_indices` (same update as a gradient mask, without full-vocabulary optimizer state). |
| `model/model_utils/checkpointing.py` | Gradient-checkpointing wrapper accepts the call signature of newer `transformers` (plain closures, extra keyword arguments). |
| `data/processor/supervised.py` | Optional answer-exposure marks (U+2063) in a response: the marked span is removed from the labels (used by one screen configuration only). |
| `train/trainer_utils.py` | `ntl_loss_func`: cross-entropy plus the options above on the coordinate block, computed on the supervised tail of the sequence only (no full `[T, V]` logits); Gaussian, annotator-scaled and digit-tree soft targets; NTL (W1), RPS, CDF expected-IoU and related terms. |
| `train/sft/trainer.py` | Uses `ntl_loss_func` when `use_ntl_loss` is set; environment variable `CE_ONLY_NO_COORD_BLOCK=1` runs plain cross-entropy through the same loss function for digit-string configurations (no coordinate block); loads the annotator sidecar; passes `logits_to_keep` for the supervised tail; attaches the optional Fourier reader, Fourier output head, nested head and multi-token-prediction heads and saves them next to the adapter; registers the callbacks below. |
| `train/callbacks.py` | `CoordEmbeddingGradMaskCallback` (gradient mask on coordinate rows), `CoordRowSmoothCallback`, `LoraWarmupFreezeCallback`. |
| `train/tuner.py` | On export, if input and output embeddings differ after merging, `tie_word_embeddings` is set to false in the exported config. |
| `chat/vllm_engine.py` | With `SamplingParams(n > 1)`, collects the final state of every sequence across stream yields instead of only the last yield. |

## Added files

| File | Content |
|---|---|
| `train/coord_reader.py` | `CoordFourierReader` (Fourier features of the value added to the input embedding of each coordinate token), `CoordFourierOutHead` (Fourier value term added to the coordinate logits), the nested coarse/fine head, and loaders used at inference. |
| `train/round12_views.py` | Training-only multi-token-prediction heads for later box coordinates (`coord_box_mtp_weight`) and a view-consistency KL term (`coord_view_kl_weight`). |

Security note (2026-12-07): the OpenAI-style API server (`src/llamafactory/api/`) comes from upstream and is not
used by this repository's pipeline. Two hardening edits were applied to it: the local-file check compares paths with
`os.path.commonpath` instead of a string prefix, and remote media fetches no longer follow redirects and time out
after 10 s. Remote media URLs are now refused unless `API_ALLOW_REMOTE_MEDIA=1` is set, because the upstream URL check is
open to DNS rebinding (the name is resolved again at fetch time). Do not expose that server to untrusted clients.
