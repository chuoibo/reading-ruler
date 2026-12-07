# Reading the Ruler: Distribution Reads of Coordinate Tokens for Answer Grounding with a Small VLM

This repository holds the code for the paper. A small vision-language model (Qwen3.5-2B with LoRA) answers a visual
question about a VizWiz image and writes a box around the image region that supports the answer. Box coordinates are
written either as digit strings or as one of 1,001 coordinate tokens `<coord_0>` ... `<coord_1000>` (the "ruler").
With the ruler, each coordinate step gives a full distribution over the values 0 to 1000. The paper compares training
targets for the two vocabularies (cross-entropy, a discretised Gaussian, an annotator-scaled Gaussian, a digit copy of
every record). It then compares reads of the same weights: the greedy value, the median, the expectation, a median
over the digit tree, and fusions over four test-time views (mixture of the distributions, median of the boxes,
lockstep decoding, and a sampled control).

The pipeline has five steps: data preparation, training, inference with a read, evaluation, and reproduction of the
paper's tables, figures and statistics.

## Repository layout

```
configs/            training configurations
  full/             the six Table 1 configurations (all training data): A, Asoft2, B, Soft2, Ann, Dual
  screen/           the 31 screen configurations of Fig. 1b and Fig. 2 (25% of the records), incl. seed replicates
  coord_tokens_desc.yaml   the 1,001 coordinate tokens and the text used to initialise their rows
  merge_template.yaml      merge settings (scripts/merge.sh writes the same keys)
ruler_grounding/    Python package
  common.py         prompt, image loading, response parsing, Hugging Face decoding path
  reads.py          reads at decoding time (greedy, median, windowed), recorder of the distributions, test-time views
  infer.py          decode a split with one read
  digit_tree.py     digit-tree median read for digit-string models
  lockstep.py       four views decoded on one shared prefix
  sampled.py        four sampled decodes of the original view (control)
  fuse_views.py     offline fusion of four view outputs (mixture, median of boxes)
  metrics.py        box IoU, size bins, error categories, annotator agreement, mask IoU
  data/             data preparation (derived images, training sets, annotator sidecars, evaluation references,
                    screen views, pseudo labels)
scripts/            command-line entry points
  prepare_data.sh   build everything under $DATA_DIR
  train.sh          train one configuration
  merge.sh          merge an adapter into the base model
  infer.sh          decode one model with one read
  evaluate.py       score prediction files (box IoU, paired bootstrap, mask IoU, offline reads)
  reproduce_paper.sh   stages: train, merge, infer, probes, analysis
paper/
  scripts/          Table 1, statistics and figures from saved predictions
  probes/           the two decoding probes of the analysis section
  reference_outputs/   the JSON and LaTeX that the scripts produced for the paper
splits/             image ids of dev and dev2, record indices of the screen set, crop windows, upright images,
                    probe image lists
tests/              CPU tests (loss code, reads, fusion, scoring)
third_party/LlamaFactory/   modified LlamaFactory (Apache-2.0), see its NOTICE.md
```

## Installation

The runs used Python 3.12 and PyTorch 2.11 built for CUDA 13.0, on Linux.

```bash
conda create -n ruler python=3.12 -y
conda activate ruler
# or: python3.12 -m venv .venv && source .venv/bin/activate

# 1. PyTorch for your CUDA version, see https://pytorch.org/get-started/locally/ (the runs used torch 2.11.0, cu130)
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0

# 2. the remaining pinned packages
pip install -r requirements.txt

# 3. the modified LlamaFactory, without its own dependency pins (no extras are needed)
pip install --no-deps -e third_party/LlamaFactory
```

The vendored LlamaFactory declares older upper bounds (for example `transformers<=5.6.0`). The paper's runs used the
versions in `requirements.txt`, and every script sets `DISABLE_VERSION_CHECK=1`. FlashAttention is optional and was
not used: the configurations run the default attention of `transformers` (PyTorch SDPA).

Check the installation (CPU only, no model is loaded):

```bash
python -c "import torch, transformers, peft, llamafactory; print(torch.__version__, transformers.__version__, peft.__version__, llamafactory.__version__)"
python -m pytest -q tests
```

### Base model

Every configuration starts from `Qwen/Qwen3.5-2B` on the Hugging Face Hub. Set `BASE_MODEL` to the Hub id or to a
local copy:

```bash
export BASE_MODEL=Qwen/Qwen3.5-2B
# or: huggingface-cli download Qwen/Qwen3.5-2B --local-dir /path/to/qwen3_5_2b && export BASE_MODEL=/path/to/qwen3_5_2b
```

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `BASE_MODEL` | none | base checkpoint (training and merging) |
| `DATA_DIR` | `./data` | prepared data |
| `OUT_DIR` | `./outputs/models` | adapters (`<name>/lora`) and merged models (`<name>/merged`) |
| `PRED_DIR` | `./outputs/preds` | predictions (`full/`, `full/views/`, `screen/`) |
| `PYTHON` | `python` | interpreter used by the shell scripts |

## Data preparation

### 1. VizWiz answer grounding

Download the dataset from the official task page, https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/
(images of the train, val and test splits, the annotation files, the per-annotator metadata and the test answer
masks). Use of the data falls under the terms stated there. Place the files as follows (rename the annotation files if
your download uses other names):

```
$DATA_DIR/vizwiz/
  train/VizWiz_train_*.jpg        train images
  val/VizWiz_val_*.jpg            val images
  test/VizWiz_test_*.jpg          test images
  gt/VizWiz_test_*.png            test answer masks (binary PNG, one per test image)
  train_grounding.json            {image_id: {question, answers, most_common_answer, answer_grounding, width, height}}
  val_grounding.json
  test_grounding.json             {image_id: {question, width, height}}
  train_metadata.json             {image_id: {question, results_worker1, results_worker2}}
  val_metadata.json               (annotator polygons on a 400 x 500 canvas)
```

Only the screen configuration sPL2 (pseudo-labelled images) needs more: the VizWiz-VQA annotations
(https://vizwiz.org/tasks-and-datasets/vqa/) as `vqa_train.json` and `vqa_val.json` in the official format, and the
VQA images in the same `train/` and `val/` folders.

### 2. Training records

The training records (`train_records_v1.json`, 9,402 records in alpaca format: 6,625 train and val images outside the
dev holdout plus 2,777 crops) hold the answers and boxes as the models saw them. They come from an earlier labelling
pipeline (boxes in ticks of the upright frame, plus two short point sets) and cannot be rebuilt exactly from the
official annotations, so the file is distributed as it is:

- download: TRAIN_RECORDS_DOWNLOAD_LINK_TBD
- sha256: `d4b6dcec7d6df895fe852f8679d832ce656453f1a6d5dce5df368c09346359b3`

### 3. Build

```bash
export DATA_DIR=$PWD/data
scripts/prepare_data.sh /path/to/train_records_v1.json                  # add --screen-extras for sAug2
```

The script runs on the CPU and writes:

| Output | Contents | Expected count |
|---|---|---|
| `derived/upright/` | train/val images with a non-trivial EXIF orientation, rotated into the pixels | 486 images |
| `derived/crops/` | crops around small and medium regions (`splits/crop_windows.json`) | 2,777 images |
| `lf/full_tokens.json`, `lf/full_digits.json` | all records, ruler tokens and digit strings | 9,402 each |
| `lf/full_dual.json` | both formats, the digit copy marked by one extra instruction line | 18,804 |
| `lf/screen_tokens.json`, `screen_digits.json` | the screen quarter (`splits/screen_record_indices.txt`) | 2,350 each |
| `lf/screen_dual.json`, `screen_dualdup.json` | digit-copy recipe on the screen, and the same file doubled | 4,700 / 9,400 |
| `lf/annot_full.json`, `lf/annot_screen.json` | annotator sidecars of the Ann and sDualAnn configurations | 8,168 / 2,048 entries |
| `lf/screen_dualansx.json` | answer-exposure view (sAnsX2) | 9,400 records, 1,012 swapped |
| `lf/screen_dualaug.json` | random-crop view (sAug2, with `--screen-extras`) | 3,352 cropped, 1,348 repeated |
| `lf/dataset_info.json` | registration of the ten dataset names used by the configurations | |
| `eval/test.json`, `dev.json`, `dev2.json` | evaluation references: question, size, reference box | 2,373 / 1,000 / 2,000 |

Reference boxes: on test, the tight box of the official answer mask; on dev and dev2, the tight box of the official
polygon (the dev2 box is clipped to the frame). dev is the holdout used for every choice; dev2 holds 2,000 further
train/val images that no screen configuration sees. The id lists are in `splits/`.

The pseudo-label set of sPL2 needs the trained sDual2 model as teacher:

```bash
python -m ruler_grounding.data.pl_teacher --model $OUT_DIR/sDual2/merged --out $DATA_DIR/pl/sDual2_teacher.jsonl
python -m ruler_grounding.data.pl_teacher --model $OUT_DIR/sDual2/merged --redo-from $DATA_DIR/pl/sDual2_teacher.jsonl \
    --out $DATA_DIR/pl/sDual2_teacher_forced.jsonl
python -m ruler_grounding.data.pl_data --teacher $DATA_DIR/pl/sDual2_teacher.jsonl \
    --teacher-forced $DATA_DIR/pl/sDual2_teacher_forced.jsonl
```

## Pretrained models

The released model is the LoRA adapter of configuration Dual (ruler, Gaussian target with sigma 2 ticks, and a digit
copy of every record). Test box IoU: 77.61 with the median read on one view, 78.14 with the four-view mixture.

- download: MODEL_DOWNLOAD_LINK_TBD (ZIP of the adapter directory as written by training, with
  `adapter_config.json` and `adapter_model.safetensors`)

The inference scripts read a merged checkpoint. Merging adds the 1,001 coordinate tokens to the base vocabulary
(`new_special_tokens_config: configs/coord_tokens_desc.yaml`, `init_special_tokens: desc_init`, `resize_vocab: true`)
and then applies the adapter, which carries the trained coordinate rows. It runs on the CPU.

```bash
mkdir -p outputs/models/Dual/lora
unzip Dual_lora.zip -d outputs/models/Dual/lora      # adapter_config.json must end up in outputs/models/Dual/lora/
export BASE_MODEL=Qwen/Qwen3.5-2B
scripts/merge.sh configs/full/Dual.yaml outputs/models/Dual/lora outputs/models/Dual/merged

scripts/infer.sh configs/full/Dual.yaml median test    # -> outputs/preds/full/Dual_test@median.jsonl (77.61)
scripts/infer.sh configs/full/Dual.yaml views test     # -> outputs/preds/full/views/Dual@tta4mix_test.jsonl (78.14)
python scripts/evaluate.py outputs/preds/full/views/Dual@tta4mix_test.jsonl --ref outputs/preds/full/Dual_test@median.jsonl
```

To merge by hand, fill in `configs/merge_template.yaml` and run it from the repository root (see the comment at its
top). The scripts do not load the adapter on top of the base model without merging.

## Training

One command per configuration; the adapter is written to `$OUT_DIR/<name>/lora`. All configurations use LoRA rank 32,
alpha 64 (the LlamaFactory default of twice the rank), dropout 0.05 on all linear layers, learning rate 5e-4 with a
cosine schedule and 10% warmup, effective batch 32, `image_max_pixels` 6,553,600, bf16 and seed 42 (43 and 44 for
the seed replicates). Training runs 4 epochs; configurations whose file holds extra records (digit copy, views, pseudo
labels) run 2 epochs or 1 pass, as set by `num_train_epochs` in each config. sSoft2ep2 is the one shorter run
(2 epochs on the single file). Ruler configurations also train the 1,001 coordinate rows of the shared embedding (set
by `scripts/train.sh`).

| Table 1 row | Command |
|---|---|
| Digits, cross-entropy | `scripts/train.sh configs/full/A.yaml` |
| Digits, Gaussian sigma=2 | `scripts/train.sh configs/full/Asoft2.yaml` |
| Ruler, cross-entropy | `scripts/train.sh configs/full/B.yaml` |
| Ruler, Gaussian sigma=2 | `scripts/train.sh configs/full/Soft2.yaml` |
| Ruler, annotator-scaled sigma | `scripts/train.sh configs/full/Ann.yaml` |
| Ruler, sigma=2 + digit copy (released) | `scripts/train.sh configs/full/Dual.yaml` |

Each file in `configs/screen/` starts with a comment that names its row in Fig. 1b or Fig. 2;
`scripts/train.sh configs/screen/<name>.yaml` trains it. Then merge every adapter that you want to decode, for example
`scripts/merge.sh configs/full/Dual.yaml`.

## Inference

`scripts/infer.sh <config> <read> [split ...]` decodes the merged model `$OUT_DIR/<name>/merged` (or `$MODEL`) on
test, dev or dev2 (defaults: dev and test for `configs/full`, dev and dev2 for `configs/screen`). Decoding uses the
Hugging Face `generate` path with greedy search and at most 384 new tokens; the prompt is built as in training. Every
row records the reference box, the predicted box and its IoU, and for ruler models the distribution of each box
coordinate (mode, median, mean, and the values with probability above 1e-4 among the top 256, renormalised).

| Read | Command | Output (under `$PRED_DIR/full`) |
|---|---|---|
| greedy | `scripts/infer.sh configs/full/B.yaml greedy test` | `B_test.jsonl` |
| median (ruler) | `scripts/infer.sh configs/full/B.yaml median test` | `B_test@median.jsonl` |
| expectation (ruler) | `python scripts/evaluate.py $PRED_DIR/full/B_test@median.jsonl --read expectation` | offline, from the recorded distributions |
| digit-tree median (digits) | `scripts/infer.sh configs/full/A.yaml digit-tree test` | `A_test@digitmedian.jsonl` |
| four-view mixture and median of boxes | `scripts/infer.sh configs/full/Dual.yaml views test` | `views/Dual@tta4mix_test.jsonl`, `views/Dual@tta4med_test.jsonl` |
| lockstep | `scripts/infer.sh configs/full/Dual.yaml lockstep test` | `views/Dual@sync4_test.jsonl` |
| sampled control | `scripts/infer.sh configs/full/Dual.yaml sampled test` | `views/Dual@samp4_test.jsonl` |

- median: each coordinate is read at the smallest value whose cumulative probability reaches 1/2, and that value is
  fed back before the next coordinate.
- expectation: the mean of each recorded distribution (`--read trunc20`: the mean within 20 ticks of the median).
- digit-tree median: the digit strings of each coordinate are enumerated (prefixes with probability at least 0.002),
  the value distribution is renormalised over the enumerated values and read at its median.
- views: the original image plus three views (bicubic scale 1.15, scale 0.85, brightness 1.15), each decoded on its own
  (median read for the ruler, greedy for digits). The mixture averages the four distributions of each coordinate and
  reads the median; the median of boxes takes the coordinate-wise median of the four boxes.
- lockstep: the four views decode one shared output; at each step their next-token distributions are averaged.
- sampled: four decodes of the original image with the coordinates sampled at temperature 1 (generator seed 0),
  fused by the coordinate-wise median; the same compute as the four views, without augmentation.

Some screen configurations need an extra flag at decoding time (ruler-digits read, coordinate grammar, extra heads);
`scripts/infer.sh` reads it from the `# eval_flags:` line of the config.

## Evaluation

```bash
python scripts/evaluate.py $PRED_DIR/full/Dual_test@median.jsonl                      # box IoU, share right, by size
python scripts/evaluate.py $PRED_DIR/full/Dual_test@median.jsonl --ref $PRED_DIR/full/A_test.jsonl   # paired difference
python scripts/evaluate.py $PRED_DIR/full/B_test@median.jsonl --read trunc20            # truncated expectation
python scripts/evaluate.py $PRED_DIR/full/Dual_test@median.jsonl --mask-iou             # mask IoU (test only)
```

- box IoU: intersection over union of the predicted and the reference box, averaged over images and reported in
  points; an image without a parsable box scores 0.
- mask IoU: the predicted box filled as a mask against the official test answer mask (the metric of the VizWiz
  challenge); the reference box is scored the same way as a ceiling.
- size bins: share of the image covered by the reference box, below 5% small, 5% to 20% medium, above 20% large.
- intervals: paired bootstrap over images, 2,000 resamples, seed 0.

## Reproducing the paper

```bash
scripts/reproduce_paper.sh train merge infer probes analysis      # or one stage at a time
```

The `analysis` stage runs on the CPU from the saved predictions and writes to `paper/results/`, `paper/tables/` and
`paper/figures/`. Compare the results with `paper/reference_outputs/`. Each script lists the prediction files that are
missing instead of guessing.

| Paper item | Script | Output |
|---|---|---|
| Table 1 | `paper/scripts/t1_full.py` | `results/t1_full.json`, `tables/t1_full.tex` |
| Effects quoted in the text (Gaussian per vocabulary, views) | `paper/scripts/test_effects.py` | `results/test_effects.json` |
| Fig. 1 (reading the ruler) | `paper/scripts/gen_figs.py reading` | `figures/fig_reading.pdf` |
| Fig. 2 (screen) | `paper/scripts/t2_screen.py`, `review_numbers.py`, then `gen_figs.py screen` | `figures/fig_screen.pdf` |
| Run SD (sB and sSoft2 at seeds 42, 43, 44 and the two digit-copy runs; pooled, df 5) | `paper/scripts/d122_noise.py` | `results/d122_noise.json` |
| Widened intervals (bootstrap SE combined with twice the run variance, Welch-Satterthwaite df) and Holm over the main family | `paper/scripts/r6_checks.py` | `results/r6_checks.json` |
| Median vs mode, split coordinates, truncated expectation, mask IoU | `paper/scripts/r1_checks.py`, `r2_checks.py` | `results/r1_checks.json`, `r2_checks.json` |
| Lockstep, sampled control, digit-tree coverage | `paper/scripts/r4_checks.py` | `results/r4_checks.json` |
| Analysis section (agreement groups, error categories, probes) | `paper/scripts/paper_numbers.py` | `results/numbers.json` |

Run `d122_noise.py` before `r6_checks.py`, and `t2_screen.py`, `review_numbers.py` and `r6_checks.py` before
`gen_figs.py`; `reproduce_paper.sh analysis` uses this order. The two probes of the analysis section (forced reference
prefix, forced crowd answer) run on the merged sDual2 model: `paper/probes/force_prefix_probe.py` and
`paper/probes/force_answer_probe.py` (see `scripts/reproduce_paper.sh probes`). One number of the analysis section
(generalisation gap on 600 seen training images) needs predictions that this release does not build;
`paper_numbers.py` skips it.

## Hardware

Each configuration was trained and decoded on one GPU: the Table 1 configurations on an RTX 4070 Ti SUPER (16 GB),
the Gaussian ruler on all data (Soft2) on an RTX 4060 Ti (16 GB), and the screen configurations and the views of the
digit model with the Gaussian (Asoft2) on an RTX 3090 (24 GB). Greedy decodes of the same weights can differ slightly
between GPU models (Asoft2 on one view: 77.40 on the RTX 4070 Ti SUPER, 77.49 on the RTX 3090), so every fused row is
compared with a one-view read decoded on the same GPU model.

## Citation

```bibtex
@inproceedings{ruler2027,
  title     = {Reading the Ruler: Distribution Reads of Coordinate Tokens for Answer Grounding with a Small VLM},
  author    = {Anonymous},
  booktitle = {IEA/AIE 2027},
  year      = {2027}
}
```

## License

The code in this repository is released under the license in `LICENSE`. `third_party/LlamaFactory` is a modified copy
of LlamaFactory (https://github.com/hiyouga/LLaMA-Factory) under the Apache License 2.0; its license, the base commit
and the list of changes are in `third_party/LlamaFactory/LICENSE`, `NOTICE.md` and `PATCH_vs_upstream.diff`. The
VizWiz data and the Qwen3.5-2B weights are not part of this repository and keep their own terms.
