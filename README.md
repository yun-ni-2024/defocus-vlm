# Reading Text Through Real Defocus Blur with a Vision-Language Model

CSC2529 Computational Imaging (Fall 2026) course project. Yun Ni, Jing-Wei Chen.

A frozen vision-language model (Qwen2-VL-2B) reads random character strings in real defocused photographs of the Helsinki Deblur Challenge 2021 (HDC2021). The pipeline has two slots: slot 1 restores the photograph, slot 2 adapts the vision encoder. The report compares five ways of filling them.

## Methods

| Report method | Slot 1 (deblur filter) | Slot 2 (vision encoder) | Evaluation config | Training config | Final checkpoint |
|---|---|---|---|---|---|
| (a) Frozen | none | original | `baseline_a` | none | none |
| (b) Deconvolution | Wiener, ADMM-TV, DPIR or RAM | original | `b_wiener`, `b_admm_tv`, `b_dpir`, `b_ram` | none | none |
| (c) Learned Wiener | learned Wiener | original | `d_text` | `train_d_text_2k` | `assets/d_text/params.json` (iteration 1500) |
| (d) Adapted encoder | none | LoRA | `c_real_text` | `train_c_real_text_8k` | `assets/c_real_text/adapter/` (iteration 6000) |
| (e) Hybrid | learned Wiener of (c) | LoRA trained on its output | `e1_ctext` | `train_e1_ctext` | `assets/e1_ctext/adapter/` (iteration 3000) |

**Note on (c) and (d).** During the project the adapted encoder was method (c) and the learned Wiener filter method (d), and the file names keep these letters. The report swaps the two, so that the learned Wiener filter comes right after the fixed deconvolution of (b) it builds on. Hence `d_*` files belong to the report's (c) Learned Wiener and `c_*` files to its (d) Adapted encoder.

The ablations of the report use `train_d_pixel` and `train_d_feature` (training loss of the filter), `c_real` (feature distillation for the encoder), `e_cd_text` (chained parts) and `e2_ctext` (a new filter for the adapter of (d)). All other configs are listed under [Other configurations](#other-configurations).

## Repository layout

| Folder | Contents |
|---|---|
| `src/data/` | HDC2021 index (which sharp and blurred photographs belong together, what they say) and image loading |
| `src/vlm/` | Qwen2-VL-2B as a text reader, the text loss, and the differentiable input formatting used to train the filter |
| `src/restore/` | Slot 1 at test time: identity, Wiener, ADMM-TV, DPIR, RAM and the trained Wiener filter |
| `src/frontend/` | The learnable Wiener filter of (c) and its training loop |
| `src/adapt/` | LoRA on the vision encoder for (d) and (e), trained with the text loss or by feature distillation |
| `src/psf_backup/`, `src/psf/` | Blind estimation of the disc radius from a photograph's power spectrum (`psf_backup` serves (c) and (e), `psf` adds an edge refinement for (b)), and calibration from line targets |
| `src/eval/` | Character accuracy, letter and digit accuracy, per-step bootstrap intervals |
| `src/plot/` | Figures of the poster and analysis figures |
| `src/utils/` | Configs and run folders: every run records its config, the commit and the machine it ran on |
| `scripts/` | Command-line entry points: `evaluate.py`, `train_wiener.py`, `train_lora.py`, `download_hdc.py`, `estimate_radii.py`, `audit_losses.py` and checks |
| `configs/` | One YAML file per evaluation or training run |
| `assets/` | Final checkpoints with their training records (`assets/<config>/`) and the final test run of every method (`assets/results/<config>/`) |
| `results/` | Letter and digit accuracy per step of the reported methods, and `score_classes.py` that computes them |
| `report/` | LaTeX source of the report; `report/figs/` holds the script of every figure |
| `docs/` | Design notes and the experiment log written during the project |
| `slurm/`, `runpod/` | Job templates for the CSLab cluster and Runpod GPU pods |

## Setup

To only look at the reported results, skip to [Usage, Section 1](#1-view-the-reported-results); it needs no setup.

### Requirements

- Linux with internet access and Python 3.11 with the `venv` module.
- An NVIDIA GPU with bfloat16 support and a driver that matches the installed PyTorch CUDA build.
- Disk space: the HDC2021 test set is about **13.3 GB to download and 16 GB after extraction** (the training set, needed only to retrain, about 50 GB), plus room for temporary archives, packages and model weights.
- To rebuild the report figures: a LaTeX distribution (TeX Live or MiKTeX) with the `mathptmx` package, which matplotlib uses to set the figures' text.

### Install

Run all commands from the folder that contains this README.

```bash
export DEFOCUS_ROOT="$HOME/defocus-repro"
mkdir -p "$DEFOCUS_ROOT"
python3.11 -m venv "$DEFOCUS_ROOT/venv"
source "$DEFOCUS_ROOT/venv/bin/activate"
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "A CUDA GPU with bfloat16 support is required"; print(torch.cuda.get_device_name(0))'
export HF_HOME="$DEFOCUS_ROOT/models/hf_home"
export TORCH_HOME="$DEFOCUS_ROOT/models/torch_home"
```

In a new terminal, set `DEFOCUS_ROOT`, activate the environment and set `HF_HOME` and `TORCH_HOME` again.

### Data and model

```bash
python scripts/download_hdc.py test
python - <<'PYTHON'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["DEFOCUS_ROOT"])
snapshot_download("Qwen/Qwen2-VL-2B-Instruct", revision="895c3a49bc3fa70a340399125c650a463535e71c",
                  local_dir=str(root / "models" / "Qwen2-VL-2B-Instruct"))
PYTHON
python -c 'from src.data.hdc import test_samples; n = len(test_samples()); assert n == 800, f"Expected 800 test images, found {n}"; print(f"{n} test images found")'
```

The download script extracts the test set to `$DEFOCUS_ROOT/data/hdc2021/test/`, where the evaluator looks for it. For an existing copy, place or link its `test/` folder there; it should directly contain `steps_0_to_4/` to `steps_15_to_19/`. DPIR and RAM download their own pretrained weights on first use.

### Checkpoints and radius cache

(a) and (b) run after the steps above. (d) and (e) read their adapters from the run folders named in their configs, and (c) and (e) read the estimated radius of every test photograph from a cache:

```bash
python - <<'PYTHON'
import os
from pathlib import Path
from shutil import copytree
import yaml

root = Path(os.environ["DEFOCUS_ROOT"])
for name in ("c_real_text", "e1_ctext"):
    cfg = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    copytree(Path(f"assets/{name}/adapter"), root / cfg["model"]["lora"], dirs_exist_ok=True)
PYTHON
python scripts/estimate_radii.py test cache/radii_test_psf_backup.json --estimator psf_backup --workers 4
```

## Usage

### 1. View the reported results

No download or GPU is needed. The final test run of every method is in `assets/results/<evaluation config>/` (`predictions.csv` holds every transcription). Its letter and digit accuracy per defocus step, as reported in the paper, is in `results/letters/` and `results/digits/`:

```bash
cat results/letters/d_text.csv
cat results/digits/d_text.csv
```

Each file lists the mean accuracy of every step and, in the row `all`, of all test photographs (digits count only the 788 photographs that contain digits). The headline numbers of the report:

| Method | Letters, all steps | Letters, step 19 | Digits, all steps | Digits, step 19 |
|---|---|---|---|---|
| (a) Frozen | 0.347 | 0.000 | 0.383 | 0.258 |
| (b) Wiener | 0.826 | 0.177 | 0.877 | 0.238 |
| (c) Learned Wiener | 0.909 | 0.564 | 0.947 | 0.610 |
| (d) Adapted encoder | 0.920 | 0.585 | 0.312 | 0.000 |
| (e) Hybrid | 0.981 | 0.896 | 0.827 | 0.290 |

The tables are computed from the saved transcriptions by

```bash
python results/score_classes.py assets/results/baseline_a assets/results/b_wiener assets/results/d_text assets/results/c_real_text assets/results/e1_ctext
```

### 2. Rerun the evaluation

After the [Setup](#setup), evaluate a method with its config:

```bash
python scripts/evaluate.py configs/baseline_a.yaml     # (a) Frozen
python scripts/evaluate.py configs/b_wiener.yaml       # (b) Wiener; also b_admm_tv, b_dpir, b_ram
python scripts/evaluate.py configs/d_text.yaml         # (c) Learned Wiener
python scripts/evaluate.py configs/c_real_text.yaml    # (d) Adapted encoder
python scripts/evaluate.py configs/e1_ctext.yaml       # (e) Hybrid
```

Each run prints its folder (`run folder: ...`). Score its letters and digits with

```bash
python results/score_classes.py "/path/to/new/run"
```

and open the CSV named after the run folder in `results/letters/` and `results/digits/`.

### 3. Retrain the learned methods

Training also needs the HDC2021 training set and the estimated radius of every training photograph:

```bash
python scripts/download_hdc.py train
python scripts/estimate_radii.py train cache/radii_train_psf_backup.json --estimator psf_backup --workers 8
```

Each training run writes `$DEFOCUS_ROOT/runs/<config name>_<time>/` with `log.csv` (training loss and validation accuracy) and one checkpoint per validation; the report keeps the checkpoint with the best validation accuracy.

```bash
python scripts/train_wiener.py configs/train_d_text_2k.yaml        # (c): copy params/it<N>.json to assets/d_text/params.json
python scripts/train_lora.py configs/train_c_real_text_8k.yaml     # (d): set model.lora in configs/c_real_text.yaml to adapters/it<N>
python scripts/train_lora.py configs/train_e1_ctext.yaml           # (e): uses assets/d_text/params.json; set model.lora in configs/e1_ctext.yaml
```

On one RTX A4500 the filter trains in about 1.5 hours and each adapter in about 2 hours.

### 4. Rebuild the report figures

The scripts in `report/figs/` draw every figure of the report from `assets/` (run them from `report/`, e.g. `python figs/class_steps.py`); `latexmk -pdf main.tex` in `report/` then builds the report. `teaser.py` and `dataset.py` also need the original photographs they show (folders set by `HDC_TEST` and `HDC_PAIRS`).

## Other configurations

Every other config in `configs/` belongs to a run that the report does not show, or only mentions:

- `baseline_sharp`: the frozen VLM on the in-focus photographs, the ceiling for every method (result in `assets/results/`).
- `c_real`, `train_c_real*`: the adapter of (d) trained by feature distillation instead of the text loss, with its learning-rate and rank-32 variants; the report's ablation of the encoder's loss (result in `assets/results/`).
- `train_c_real_text`, `train_c_real_text_lr1e-3`, `train_c_real_text_lr1e-4`: the 3000-iteration learning-rate comparison for (d); the best rate was run for 8000 iterations as `train_c_real_text_8k`.
- `train_d_text`: the first, 500-iteration run of (c). `train_d_pixel*` and `train_d_feature*` (with `d_pixel`, `d_feature`): the filter trained with the pixel and feature losses, the report's loss ablation (training records in `assets/d_pixel/` and `assets/d_feature/`, not run on the test set).
- `e_cd_feature`, `e1_cfeature`, `e2_cfeature`: the three ways of combining the two slots with the feature-distillation adapter instead of the text-loss one (results in `assets/results/`); they lead to the same conclusion as the text-loss versions in the report.
- `b_*_calibrated`, `b_wiener_calibrated_retuned`: (b) with the radius calibrated per defocus step instead of estimated from the photograph; dropped, since every method may use only the photograph itself at test time (no saved results).
- `b_*_smoke`: quick checks of (b) on steps 0, 7 and 19.
