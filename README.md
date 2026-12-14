# Weight or Target? A Controlled Study of Consistency Learning under Partial Occlusion

Code for the manuscripts in `manuscripts/`: consistency learning under partial occlusion for
fine-grained pet classification (Oxford-IIIT Pet, 37 breeds).

Every method is a special case of a **weight--target** framework

```
L = (1/B) Σ CE(z_i, y_i)  +  λ · (1/B) Σ w_i · D(t_i ‖ q_i)
```

so **each experiment is a single YAML file** specifying the pair `(w_i, t_i)`. This document
covers how to run things; all numbers live in the manuscripts.

---

## 1. Setup

```bash
conda env create -f environment.yaml && conda activate vcc-pets
```

Requires PyTorch ≥ 2.2, torchvision, `timm` (for the wider backbone list), PyYAML, NumPy and
Pillow. The first run downloads ImageNet weights into the `timm` cache.

## 2. Data

Download [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) (`images.tar.gz`,
`annotations.tar.gz`) and extract into `datasets/Oxford-IIIT_Pet_Dataset/` so that `images/` and
`annotations/trimaps/` exist. Then build the train/val/test splits:

```bash
python -m datasets.preprocessing_data --root datasets/Oxford-IIIT_Pet_Dataset --summarize
```

The official split is preserved: `trainval.txt` is divided 80/20 per class into train and
validation, and `test.txt` is kept as the test set. Training triggers this step automatically if
the split files are missing, but **run it beforehand when training in parallel** so that several
processes do not write the same file.

Options: `--split-dir`, `--val-ratio`, `--seed`, `--overwrite`.

## 3. Pretrained checkpoints

Trained checkpoints and per-run result files are available here:

**https://drive.google.com/drive/folders/1tyHQ4aV61aNO-biHbOpvgwIUWg_58nv1?usp=drive_link**

Place a downloaded experiment directory under `checkpoints/` so that the layout matches
`checkpoints/<name>/seed<k>/best.pth`, after which it can be evaluated or aggregated directly
(Sect. 7) without retraining.

## 4. Training a single experiment

```bash
python tools/train.py --config configs/e6_vcc.yaml
```

```bash
python tools/train.py --config configs/e0_baseline.yaml --seeds 0 1 2
```

Quick end-to-end check of the pipeline (few epochs, few batches, one seed):

```bash
python tools/train.py --config configs/e6_vcc.yaml --debug
```

Override any configuration key without editing the YAML:

```bash
python tools/train.py --config configs/e6_vcc.yaml --set loss.consistency.lambda=2 loss.consistency.target.k=3
```

Resume an interrupted run:

```bash
python tools/train.py --config configs/e6_vcc.yaml --seeds 0 --resume checkpoints/e6_vcc/seed0/last.pth
```

Other flags: `--name` `--seed` `--epochs` `--batch-size` `--backbone` `--device` `--workers`
`--output-root` `--amp/--no-amp` `--eval-split` `--no-final-eval`.

**Outputs** go to `checkpoints/<name>/seed<k>/`: `best.pth` (weights only, ~43 MB), `last.pth`
(with optimiser state, needed for `--resume`), `history.json`, `cost.json`, `sweep_test.json`,
`config.yaml` and `train.log`. Multi-seed runs also write
`checkpoints/<name>/summary.{json,md}`.

### Disk usage

`output.keep_last: false` is the default, so `last.pth` is deleted **after** a run completes
(an interrupted run keeps it, so resuming still works). To keep metrics only and no weights:

```bash
python tools/train.py --config configs/e6_vcc.yaml --set output.keep_best=false
```

## 5. Changing the backbone

```bash
python tools/train.py --config configs/backbones/vcc_resnet50.yaml
```

```bash
python tools/train.py --config configs/e6_vcc.yaml --backbone convnext_tiny
```

`configs/backbones/` ships ResNet-50, ConvNeXt-Tiny, EfficientNet-B0, MobileNetV3, ViT-S/16 and
a matching baseline for ResNet-50. Any `timm` model name works through `--backbone`; heavier
backbones need a smaller batch, e.g. `--batch-size 32`.

## 6. Running many experiments in parallel on one GPU

```bash
bash tools/run_ablations.sh
```

```bash
JOBS=2 WORKERS=6 SEEDS="0 1 2" bash tools/run_ablations.sh
```

Preview the queue without running anything:

```bash
DRY_RUN=1 bash tools/run_ablations.sh
```

Select a different group of configurations:

```bash
CONFIGS="configs/e*.yaml configs/backbones/*.yaml" bash tools/run_ablations.sh
```

The script builds the data splits and preloads ImageNet weights **once** before forking, skips
experiments that already have a `summary.json` (so it is safe to interrupt and rerun), and starts
a new job only while enough GPU and system memory is free. Each experiment logs to
`checkpoints/_logs/<name>.log`.

Environment variables: `JOBS` (concurrent jobs, default 3) · `WORKERS` (num_workers per job, 4) ·
`SEEDS` ("0") · `CONFIGS` (`configs/ablations/*.yaml`) · `MIN_FREE_MB` (2800) ·
`MIN_FREE_RAM_MB` (5000) · `STAGGER` (25 s between launches) · `FORCE=1` (rerun finished
experiments) · `DRY_RUN=1` · `EXTRA_SET` (a `--set` string applied to every job) · `LOG_DIR` ·
`PYTHON`.

To survive a closed terminal and keep the machine awake for a long batch:

```bash
systemd-inhibit --what=idle:sleep nohup bash tools/run_ablations.sh > checkpoints/_logs/runner.log 2>&1 &
```

## 7. Evaluation

The test protocol is identical for every experiment: foreground occluders are generated with a
fixed seed at ρ ∈ {0, 0.1, 0.3, 0.5, 0.7}. It is declared under the `eval.occlusion` branch and is
**independent** of how occlusion is applied during training, so baselines trained without
consistency are measured on exactly the same test sets.

```bash
python tools/eval.py --checkpoint checkpoints/e6_vcc/seed0/best.pth --latex
```

Add relative degradation RD(ρ) against a baseline run:

```bash
python tools/eval.py --checkpoint checkpoints/e6_vcc/seed0/best.pth --baseline checkpoints/e0_baseline/seed0/sweep_test.json
```

Aggregate several experiments and seeds into a mean ± std table (quote the pattern so the shell
does not expand it):

```bash
python tools/eval.py --aggregate "checkpoints/*/seed*/sweep_test.json" --latex
```

Other flags: `--config` (defaults to the configuration stored in the checkpoint) ·
`--split val|test` · `--rhos` · `--out` · `--tag` · `--save-reliability` · `--batch-size` ·
`--workers` · `--set`.

Metrics: Top-1, Top-5, macro-F1, ECE (15 bins), NLL, Brier, AUC_occ and RD(ρ). `--latex` prints a
row ready to paste into the manuscript tables.

## 8. Building the manuscripts

```bash
cd manuscripts && tectonic main.tex
```

```bash
cd manuscripts/Springer_Nature_Lecture_Notes_in_Computer_Science && tectonic vcc.tex
```

`main.tex` is the Vietnamese long version (XeLaTeX, `fontspec`); `vcc.tex` is the 14-page English
LNCS version. Both share `manuscripts/refs.bib`. With `xelatex` instead of `tectonic`:
`xelatex main && bibtex main && xelatex main && xelatex main`.

## 9. Repository layout

```
configs/      one YAML per experiment, inheriting through the `_base_` key
  _base_.yaml           shared defaults (data, model, training, evaluation)
  e0..e6*.yaml          main experiments: baseline, Random Erasing, foreground occlusion,
                        fixed consistency, visibility gating, + confidence gating,
                        VCC, Soft Augmentation, VCC via temperature
  ablations/            k, λ, the gate h, gate combination, divergence D, class prior,
                        teacher temperature, CAM-weighted visibility, occluder shape and
                        fill, split BN, CE on both branches
  backbones/            ResNet-50, ConvNeXt-T, EfficientNet-B0, MobileNetV3, ViT-S/16
datasets/     preprocessing_data.py (splits) · dataset.py (occlusion, visibility v) · dataloader.py
models/       backbone.py (timm/torchvision, split BN) · model.py (f_θ, CAM for semantic v)
utils/        loss.py (weight--target framework) · metrics.py (ECE, AUC_occ, RD) · utils.py
trainers/     vcc_trainer.py (2B-batch training loop, ρ sweep, multi-seed aggregation)
tools/        train.py · eval.py · run_ablations.sh
options/      train_option.py · eval_option.py
manuscripts/  main.tex (Vietnamese) · Springer_.../vcc.tex (English LNCS) · refs.bib
checkpoints/  run outputs (git-ignored)
```

## 10. Frequently used configuration keys

| Key | Meaning |
|---|---|
| `loss.ce_branch` | `clean` \| `occ` \| `both` --- which branch receives cross-entropy |
| `loss.consistency.enabled` | enable or disable the consistency term |
| `loss.consistency.lambda` | strength λ |
| `loss.consistency.divergence` | `kl` \| `ce` \| `js` \| `mse` |
| `loss.consistency.target.kind` | `pred` \| `vcc` \| `soft_aug` \| `vcc_temp` \| `onehot` |
| `loss.consistency.target.k` | exponent k in α(v) = 1 − (1−v)^k |
| `loss.consistency.gate.visibility.kind` | `none` \| `linear` \| `poly` \| `hard` \| `sigmoid` |
| `loss.consistency.gate.confidence.kind` | `none` \| `linear` \| `power` \| `hard` \| `softmatch` |
| `loss.visibility_source` | `pixel` \| `semantic` (requires `data.return_masks: true`) |
| `data.occlusion.strategy` | `foreground_coverage` \| `random_erasing` |
| `data.occlusion.shape` / `.fill` | `rect`\|`blob`\|`mixed` / `mean`\|`gray`\|`noise`\|`texture` |
| `data.occlusion.rho_range` | range of ρ during training |
| `eval.rhos` / `eval.val_rhos` | occlusion levels for testing / for validation |
| `model.backbone` / `model.split_bn` | backbone name / separate BatchNorm per branch |
| `output.keep_best` / `output.keep_last` | keep or delete weights once a run finishes |
