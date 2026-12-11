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

```
.
├── src/                    project code, imported by the scripts
│   ├── data/               HDC2021 index (which photographs pair up, what they say) and image loading
│   ├── vlm/                Qwen2-VL-2B as a text reader, the text loss, differentiable input formatting
│   ├── restore/            slot 1 at test time: identity, Wiener, ADMM-TV, DPIR, RAM, trained Wiener filter
│   ├── frontend/           the learnable Wiener filter of (c) and its training loop
│   ├── adapt/              LoRA on the vision encoder for (d) and (e), text loss or feature distillation
│   ├── psf_backup/         blind disc-radius estimate from the power spectrum, used by (c) and (e)
│   ├── psf/                the same estimate with an edge refinement for light blur, used by (b); calibration
│   ├── eval/               character accuracy, letter and digit accuracy, per-step bootstrap intervals
│   ├── plot/               poster and analysis figures
│   └── utils/              configs and run folders: each run records its config, commit and machine
├── scripts/                command-line entry points (evaluate, train, download, estimate radii, checks, plots)
├── configs/                one YAML file per evaluation or training run
├── assets/
│   ├── <config>/           final checkpoint of a trained method and its training records
│   ├── results/<config>/   final test run of every method: transcriptions and per-step accuracy
│   └── figures/            rendered poster and analysis figures
├── results/                letter and digit accuracy per step of the reported methods, and the script for it
├── report/                 LaTeX source of the report
│   └── figs/               the script of every figure in the report
├── docs/                   design notes and experiment log written during the project
├── slurm/, runpod/         job templates for the CSLab cluster and Runpod GPU pods
├── requirements.txt        pinned Python packages
└── README.md
```

## Data

The project uses the [Helsinki Deblur Challenge 2021](https://www.fips.fi/HDC2021.php) dataset (CC BY 4.0). A beam splitter lets an in-focus camera (CAM01) and a defocused camera (CAM02) photograph the same printed text: three lines of random letters and digits in Times or Verdana. The defocused camera is set to 20 defocus steps, from nearly sharp (step 0) to severely blurred (step 19). Every step has 200 training and 40 test pairs of 16-bit grayscale photographs (2360 × 1460), split evenly between the fonts. The training text contains letters only; the test text contains letters and digits.

| Split | Zenodo record | Files | Size |
|---|---|---|---|
| test | [5713637](https://zenodo.org/records/5713637) | 4 zips, five steps each | 13.3 GB (16 GB extracted) |
| training | [4916176](https://zenodo.org/records/4916176) (version 1.1) | 20 zips, one per step | about 50 GB |

`python scripts/download_hdc.py test|train|all` downloads the chosen split into `$DEFOCUS_ROOT/data/hdc2021/` (see [Setup](#setup)). It resumes a partial download, checks each zip's MD5 against the value Zenodo publishes, extracts it and deletes the zip; files already extracted are skipped, so it can be run again after an interruption. It uses only the Python standard library. The result is

```
$DEFOCUS_ROOT/data/hdc2021/
├── test/steps_<a>_to_<b>/CAM01_focused|CAM02_blurred/focusStep_<N>_<font>_size_30_sample_<k>.tif
└── train/step<N>/<Times|Verdana>/CAM01|CAM02/focusStep_<N>_<font>_size_30_sample_<k>.tif
```

Viewing the results and redrawing the report figures need no download (see [Usage](#usage)).

## Setup

To only look at the reported results or redraw the report figures, skip to [Usage](#usage); Sections 1 and 4 need none of this setup.

### Requirements

- To redraw the figures: any machine with Python 3, and a LaTeX distribution (TeX Live or MiKTeX) with the `mathptmx` package, which matplotlib uses to set the figures' text. No GPU.
- To evaluate or train: Linux with internet access, Python 3.11 with the `venv` module, and an NVIDIA GPU with bfloat16 support and a driver that matches the installed PyTorch CUDA build. The disk space of the [data](#data), plus room for temporary archives, packages and model weights.

### Install

Run all commands from the folder that contains this README. `DEFOCUS_ROOT` is the folder for everything that is not in the repository: the dataset, the model weights, the run folders of evaluation and training, and the radius caches.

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

Download the test set (see [Data](#data)) and the model weights, then check that all 800 test pairs are found:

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

For an existing copy of HDC2021, place or link its `test/` folder at `$DEFOCUS_ROOT/data/hdc2021/test/` instead. DPIR and RAM download their own pretrained weights on first use.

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

Each run writes `$DEFOCUS_ROOT/runs/<config name>_<time>/` and prints it (`run folder: ...`). The folder holds

- `predictions.csv`: one row per test photograph (`step`, `font`, `number`, `file`, `truth`, `prediction`, `accuracy`), where `accuracy` is the character accuracy of the whole transcription;
- `summary.csv`: per step the number of photographs, the mean character accuracy and its 95% bootstrap interval (`step`, `n`, `mean`, `ci_low`, `ci_high`);
- `config.yaml` and `meta.json`: the config and the commit and machine of the run.

The runs saved in `assets/results/` are such folders. Score a run's letters and digits with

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

This needs no dataset and no GPU, only a few packages and LaTeX (see [Requirements](#requirements)):

```bash
python -m pip install numpy matplotlib rapidfuzz pillow
cd report
python figs/class_steps.py        # any script of the table below
latexmk -pdf main.tex             # build the report
```

| Figure | Script (in `report/figs/`) | Data |
|---|---|---|
| 1 | `teaser.py` | two test photographs, and `assets/results/{baseline_sharp,baseline_a}` |
| 2, 3 | drawn in draw.io (`pipeline.pdf`, `hybrid.pdf`) | none |
| 4 | `otf_lobes.py` | none (the disc OTF) |
| 5 | `dataset.py` | eight test photographs |
| 6 | `deconv_steps.py` | `assets/results/{baseline_a,b_*}` |
| 7, 9 | `class_steps.py` (`letters_steps.pdf`, `digits_steps.pdf`) | `assets/results/{baseline_a,b_wiener,d_text,c_real_text,e1_ctext}` |
| 8 | `learned_filter.py` (uses `learned_k.py`, `transfer.py`) | `assets/d_text/params.json`, `assets/radius_table.json` |
| 10, Table 2 | `example.py` | one test photograph as saved in `report/final_report_veriosn1/poster-example.png`, and `assets/results/*/predictions.csv` |
| 11 | `ablation.py` (uses `loss_ablation.py`) | `assets/{d_pixel,d_feature,d_text}/training/<run>/log.csv`, `assets/results/{e_cd_text,e2_ctext,e1_ctext}` |

`teaser.py` and `dataset.py` show original photographs, which `figs/fetch_photos.py` fetches the first time: it reads only those ten photographs out of the test zips on Zenodo (about 60 MB instead of 13 GB) into `report/figs/photos/`. `combination.py` draws an earlier version of Figure 11 (ii), with letters and digits; it is not in the report.

### 5. Other analyses

- **Loss audit** (only the text loss ranks the filters as accuracy does): `scripts/audit_losses.py` restores every validation photograph with a few saved filters (the start, and the ends of the pixel-loss and feature-loss runs), computes all three losses per photograph and compares them with reading accuracy. It needs the training set, a GPU and the run folders of those trainings; its docstring gives the command. The output used in the report is `assets/d_text/loss_audit.csv`.
- **Settings of (b)**: `python scripts/tune_wiener.py sweep <output folder>` writes the configs that screen four Wiener regularization strengths on 40 training photographs, and `confirm --regularization <values>` those that compare the best two on 120 others. ADMM-TV (TV weight, ADMM penalty, iterations), DPIR (iterations, starting noise level) and RAM (noise level, tile stitching) were screened in the same way on a few dozen training photographs, with hand-written configs. The chosen settings are in `configs/b_*.yaml`.
- **Poster figures**: `scripts/plot_main.py`, `plot_char_classes.py`, `plot_scatter.py`, `plot_filter.py` and `plot_losses.py` draw from `assets/` into `assets/figures/`; `plot_examples.py` and `plot_motivation.py`, and the example of `plot_main.py`, also need the test set of the [Setup](#setup). These scripts import `src/` and need the full installation.

## Other configurations

Every other config in `configs/` belongs to a run that the report does not show, or only mentions:

- `baseline_sharp`: the frozen VLM on the in-focus photographs, the ceiling for every method (result in `assets/results/`).
- `c_real`, `train_c_real*`: the adapter of (d) trained by feature distillation instead of the text loss, with its learning-rate and rank-32 variants; the report's ablation of the encoder's loss (result in `assets/results/`).
- `train_c_real_text`, `train_c_real_text_lr1e-3`, `train_c_real_text_lr1e-4`: the 3000-iteration learning-rate comparison for (d); the best rate was run for 8000 iterations as `train_c_real_text_8k`.
- `train_d_text`: the first, 500-iteration run of (c). `train_d_pixel*` and `train_d_feature*` (with `d_pixel`, `d_feature`): the filter trained with the pixel and feature losses, the report's loss ablation (training records in `assets/d_pixel/` and `assets/d_feature/`, not run on the test set).
- `e_cd_feature`, `e1_cfeature`, `e2_cfeature`: the three ways of combining the two slots with the feature-distillation adapter instead of the text-loss one (results in `assets/results/`); they lead to the same conclusion as the text-loss versions in the report.
- `b_*_calibrated`, `b_wiener_calibrated_retuned`: (b) with the radius calibrated per defocus step instead of estimated from the photograph; dropped, since every method may use only the photograph itself at test time (no saved results).
- `b_*_smoke`: quick checks of (b) on steps 0, 7 and 19.

## Acknowledgements

The HDC2021 photographs are by Juvonen, Siltanen and Silva de Moura (Finnish Inverse Problems Society), under CC BY 4.0. The reader is [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) (Apache 2.0). DPIR and RAM come from [DeepInverse](https://deepinv.org/) (BSD 3-Clause).
