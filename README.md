# moefsd

`moefsd` is a speech deepfake detection research project built around a multi-expert framework, uncertainty-aware routing, and incremental score fusion.

The codebase focuses on two levels of modeling:

1. A single detector with four experts operating on different speech views.
2. A score-level fusion module that can calibrate and fuse multiple detectors, and can be extended incrementally when new detectors are added.

This repository mainly contains:

- core model code in `fresh_moe_asv/`
- training and evaluation scripts in `scripts/`
- experiment logs and run directories generated during local research

## Installation

This repository was developed in a local research environment rather than as a packaged library, so the easiest setup is a Python environment with PyTorch and the listed dependencies installed manually.

Example:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use GPU training, install the PyTorch / torchaudio / torchvision versions that match your CUDA environment.

## Method Overview

The current detector follows a four-expert design:

- `C1`: XLS-R based phonetic representation branch with graph-attentive modeling
- `C2`: log-spectrogram branch with ResNet18
- `C3`: 2D-DCT time-frequency branch with BiGRU
- `C4`: raw waveform branch with Sinc-style front-end / RawNet-style modeling

Inside a single detector, the main components are:

- four expert branches
- evidential head for uncertainty estimation
- router for expert weighting
- four routing modes:
  - `soft_moe`
  - `hard_top1_moe`
  - `sparse_top2_moe`
  - `uncertainty_aware_moe`
- fused embedding with `OCSoftmax` classification

In the current staged pipeline, we also support training each base channel independently, freezing them, and fitting a separate decision module afterward.

## Repository Structure

```text
fresh_moe_asv/
  audio.py
  data.py
  model.py
  score_fusion.py

scripts/
  train_fresh_moe_asv.py
  train_best_scheme_cfad.py
  train_incremental_fresh_moe_asv.py
  fit_base_channel_decision_module.py
  incremental_score_fusion.py
  eval_cfad_noise_checkpoint_multi_dataset.py
  launch_*.sh

config/
  local_asvspoof_env.sh
```

Key files:

- `fresh_moe_asv/model.py`: four-expert detector, routing, uncertainty branch, OCSoftmax head
- `fresh_moe_asv/data.py`: ASVspoof / CFAD / ReplayDF / EchoFake related dataset utilities
- `fresh_moe_asv/score_fusion.py`: calibration, reliability-weighted fusion, threshold fitting
- `scripts/train_best_scheme_cfad.py`: single-channel / base detector training
- `scripts/fit_base_channel_decision_module.py`: frozen-detector decision module fitting
- `scripts/incremental_score_fusion.py`: incremental score-fusion utility

## Supported Research Lines

This project currently covers several related experiment lines.

### 1. Four routing schemes on shared detector backbone

The four main routing variants are:

- `scheme1_soft_moe`
- `scheme2_hard_top1_moe`
- `scheme3_sparse_top2_moe`
- `scheme4_uncertainty_aware_moe`

Earlier experiments showed that `scheme3_sparse_top2_moe` was the best among the four on ASVspoof2019 LA eval and ASVspoof2021 LA eval.

### 2. OCSoftmax-based detector training

The training path was later switched to `OCSoftmax`, where:

- fused embedding uses `OCSoftmax`
- expert embeddings also use `OCSoftmax`
- evidential branch is retained for uncertainty estimation and routing

### 3. Incremental / continual learning style training

This repository also includes an incremental training path:

- stage-wise training protocol
- replay buffer
- optional distillation
- expert freezing after stage 0
- router / heads update in later stages

Main script:

- `scripts/train_incremental_fresh_moe_asv.py`

### 4. Staged base-detector + decision-module pipeline

The current staged strategy is:

1. train four base detectors independently (`C1` to `C4`)
2. freeze them
3. fit per-detector calibration
4. perform reliability-weighted fusion
5. fit final threshold

This path is useful when:

- you want cleaner analysis of each expert branch
- you want to add or replace detectors later
- you want an incrementally extensible score-level fusion module

Main scripts:

- `scripts/launch_stage1_base_and_decision_pipeline.sh`
- `scripts/fit_base_channel_decision_module.py`
- `scripts/incremental_score_fusion.py`

## Datasets Used In Local Experiments

The local experiments in this workspace reference the following datasets:

- `ASVspoof2019 LA`
- `ASVspoof2021 LA`
- `CFAD`
- `ReplayDF`
- `EchoFake`
- `RIRS_NOISES`
- `MUSAN`
- local evaluation sets such as:
  - `聚合`
  - `jd.rar`
  - `fs_d8_16k16bit_v2.0`

Important note:

- this repository does not package those datasets
- local paths in scripts assume they already exist on the machine
- before running experiments, copy `config/local_asvspoof_env.example.sh` to `config/local_asvspoof_env.sh` and update the paths for your machine

## Quick Start

1. Create and activate your Python environment.
2. Install dependencies from `requirements.txt`.
3. Copy the local environment template:

```bash
cp config/local_asvspoof_env.example.sh config/local_asvspoof_env.sh
```

4. Edit dataset paths and Python path in `config/local_asvspoof_env.sh`.
5. Run the training or evaluation script you need.

## Typical Training Scripts

### Four-scheme detector training

```bash
bash scripts/launch_four_schemes_tmux.sh
```

### Four base-channel detectors

```bash
bash scripts/launch_four_base_channels_stage1_tmux.sh
```

### Stage-1 base training + automatic decision-module fitting

```bash
bash scripts/launch_stage1_base_and_decision_pipeline.sh
```

### Incremental score fusion with existing detector score files

```bash
python scripts/incremental_score_fusion.py \
  --model-in logs/base_channel_decision_module/fusion_model_stage1_20260417.json \
  --eval-detector c1=path/to/c1.tsv \
  --eval-detector c2=path/to/c2.tsv \
  --eval-detector c3=path/to/c3.tsv \
  --eval-detector c4=path/to/c4.tsv \
  --output-json logs/fusion_eval.json
```

## Decision Module

The score-level decision module is implemented in `fresh_moe_asv/score_fusion.py`.

Its workflow is:

1. load detector score files
2. fit per-detector logistic calibration
3. estimate detector reliability
4. fuse calibrated logits with reliability-weighted averaging
5. fit final threshold by either:
   - `eer`
   - `precision_missing`

This design supports incremental extension:

- existing detector calibrations can be kept unchanged
- new detectors can be added later
- only the newly added detector needs calibration
- threshold can be optionally refit afterward

## Recent Local Experiment Snapshot

Some representative local findings from this workspace:

- on earlier four-scheme experiments, `scheme3_sparse_top2_moe` performed best on ASVspoof2019 LA eval and ASVspoof2021 LA eval
- in the staged base-detector setup on `CFAD noise`, `C1` was the strongest single base detector
- the staged decision module completed successfully and produced:
  - `logs/base_channel_decision_module/fusion_model_stage1_20260417.json`
  - `logs/base_channel_decision_module/eval_stage1_20260417.json`

At the same time, cross-domain results on local sets such as `聚合` and `jd` showed strong distribution mismatch, meaning:

- detector and threshold settings fitted on `CFAD` do not transfer well directly
- simply changing the threshold helps only partially
- domain-adaptive calibration or re-fitting on target-domain labeled scores is likely necessary

## Reproducibility Notes

Because this workspace was used as an active research environment, the following directories are large and are not meant for source control:

- `runs/`
- `runs_cfad/`
- `runs_incremental/`
- `runs_ocsoftmax*/`
- `logs/`
- `tmp/`

Only code, configuration, and lightweight documents should be tracked in Git.

## License

No license file is included yet. Add one before public release if needed.
