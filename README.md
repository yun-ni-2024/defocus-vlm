# Reading Text Through Real Defocus Blur with a Vision-Language Model

CSC2529 Computational Imaging (Fall 2026) course project. Yun Ni, Jing-Wei Chen.

A frozen vision-language model (Qwen2-VL-2B) reads random character strings in real defocused photographs of the Helsinki Deblur Challenge 2021 (HDC2021). The pipeline has two slots: slot 1 restores the photograph, slot 2 adapts the vision encoder. The report compares five ways of filling them.

## Methods

| Report method | Slot 1 (deblur filter) | Slot 2 (vision encoder) | Evaluation config | Training config | Final checkpoint |
|---|---|---|---|---|---|
| (a) Frozen | none | original | `baseline_a` | none | none |
| (b) Deconvolution | Wiener, ADMM-TV, DPIR or RAM | original | `b_wiener`, `b_admm_tv`, `b_dpir`, `b_ram` | none | none |
| (c) Learned Wiener | learned Wiener | original | `d_text` | `train_d_text_2k` | `assets/d_text/params.json` |
| (d) Adapted encoder | none | LoRA | `c_real_text` | `train_c_real_text_8k` | `assets/c_real_text/adapter/` |
| (e) Hybrid | learned Wiener of (c) | LoRA trained on its output | `e1_ctext` | `train_e1_ctext` | `assets/e1_ctext/adapter/` |

**Note:** in file names, `d_*` is method (c) and `c_*` is method (d) since we swapped their order in the final report.

Ablations: `train_d_pixel` and `train_d_feature` (filter loss), `c_real` (encoder loss), `e_cd_text` (chained) and `e2_ctext` (new filter). [Other configurations](#other-configurations) covers the rest.

## Repository layout

```
.
├── src/
│   ├── data/               dataset index and image loading
│   ├── vlm/                Qwen2-VL-2B reader and text loss
│   ├── restore/            slot 1 at test time, one file per filter
│   ├── frontend/           learned Wiener filter (c) and its training
│   ├── adapt/              LoRA training for (d) and (e)
│   ├── psf/                disc radius estimate and calibration
│   ├── eval/               accuracy metrics
│   ├── plot/               one script per report figure
│   └── utils/              configs and run folders
├── scripts/                command-line entry points
├── configs/                one YAML file per run
├── assets/
│   ├── <config>/           trained weights and training logs
│   ├── results/<config>/   test transcriptions of each method
│   ├── scores/             letter and digit accuracy per step
│   ├── figures/            report figures (PDF, PNG, SVG) and Table 2
│   ├── inputs/             source image of Figure 10
│   └── *.json, *.npz       data for the radius estimate
├── slurm/, runpod/         GPU job templates
└── requirements.txt        pinned Python packages
```

## Data

The project uses the [Helsinki Deblur Challenge 2021](https://www.fips.fi/HDC2021.php) dataset (CC BY 4.0): pairs of in-focus and defocused photographs of printed random strings, at 20 defocus steps from nearly sharp (0) to severely blurred (19). The training text has letters only, the test text letters and digits.

| Split | Pairs per step | Zenodo record | Download |
|---|---|---|---|
| test | 40 | [5713637](https://zenodo.org/records/5713637) | 13.3 GB (16 GB extracted) |
| training | 200 | [4916176](https://zenodo.org/records/4916176) | about 50 GB |

Evaluation needs the test set, and training needs both. After installing (see [Setup](#setup)), download them with

```bash
python scripts/download_hdc.py test     # or train, or all
```

The script can be rerun after an interruption. It extracts the photographs to

```
$DEFOCUS_ROOT/data/hdc2021/
├── test/steps_<a>_to_<b>/CAM01_focused|CAM02_blurred/*.tif
└── train/step<N>/<Times|Verdana>/CAM01|CAM02/*.tif
```

## Setup

**Requirements:** Linux, Python 3.11, an NVIDIA GPU with bfloat16 support, and LaTeX (TeX Live or MiKTeX) for the text in the figures. Run all commands from the repository root.

**1. Install.** `DEFOCUS_ROOT` is the folder for the dataset, models, runs and caches. Set the three variables again in every new terminal.

```bash
export DEFOCUS_ROOT="$HOME/defocus-vlm-data"
export HF_HOME="$DEFOCUS_ROOT/models/hf_home"
export TORCH_HOME="$DEFOCUS_ROOT/models/torch_home"
python3.11 -m venv "$DEFOCUS_ROOT/venv"
source "$DEFOCUS_ROOT/venv/bin/activate"
pip install -r requirements.txt
```

**2. Download the test set and the model.**

```bash
python scripts/download_hdc.py test
hf download Qwen/Qwen2-VL-2B-Instruct --revision 895c3a49bc3fa70a340399125c650a463535e71c \
    --local-dir "$DEFOCUS_ROOT/models/Qwen2-VL-2B-Instruct"
```

**3. Copy the adapters of (d) and (e)** to where their configs expect them.

```bash
D="$DEFOCUS_ROOT/runs/train_c_real_text_8k_20261127-060912/adapters/it6000"
E="$DEFOCUS_ROOT/runs/train_e1_ctext_20261127-204300/adapters/it3000"
mkdir -p "$D" "$E"
cp assets/c_real_text/adapter/* "$D"
cp assets/e1_ctext/adapter/* "$E"
```

**4. Estimate the blur radius of every test photograph,** used by (c) and (e).

```bash
python scripts/estimate_radii.py test cache/radii_test_psf_backup.json --estimator psf_backup --workers 4
```

## Usage

### 1. View the results

`assets/results/<config>/predictions.csv` holds every test transcription. `assets/scores/letters/<config>.csv` and `assets/scores/digits/<config>.csv` hold the accuracy at each defocus step and, in row `all`, over all test photographs. The main numbers are

| Method | Letters, all steps | Letters, step 19 | Digits, all steps | Digits, step 19 |
|---|---|---|---|---|
| (a) Frozen | 0.347 | 0.000 | 0.383 | 0.258 |
| (b) Wiener | 0.826 | 0.177 | 0.877 | 0.238 |
| (c) Learned Wiener | 0.909 | 0.564 | 0.947 | 0.610 |
| (d) Adapted encoder | 0.920 | 0.585 | 0.312 | 0.000 |
| (e) Hybrid | 0.981 | 0.896 | 0.827 | 0.290 |

To recompute the scores of a run:

```bash
python scripts/score_classes.py assets/results/d_text
```

### 2. Rerun the evaluation

```bash
python scripts/evaluate.py configs/d_text.yaml
```

The configs of all methods are listed in [Methods](#methods). Each run writes its transcriptions (`predictions.csv`) and accuracy per step (`summary.csv`) to `$DEFOCUS_ROOT/runs/<config>_<time>/`. Pass that folder to `scripts/score_classes.py` for the letter and digit accuracy.

### 3. Retrain the learned methods

Download the training set and estimate its blur radii first:

```bash
python scripts/download_hdc.py train
python scripts/estimate_radii.py train cache/radii_train_psf_backup.json --estimator psf_backup --workers 8
```

Then train each method:

```bash
python scripts/train_wiener.py configs/train_d_text_2k.yaml       # (c), about 1.5 hours on an RTX A4500
python scripts/train_lora.py configs/train_c_real_text_8k.yaml    # (d), about 2 hours
python scripts/train_lora.py configs/train_e1_ctext.yaml          # (e), about 2 hours, uses the filter of (c)
```

Each run logs its validation accuracy in `log.csv` and saves a checkpoint at every validation. We report the checkpoint with the best validation accuracy. To evaluate a new one, copy the filter to `assets/d_text/params.json`, or set `model.lora` in the evaluation config to the adapter folder.

### 4. Redraw the report figures

`assets/figures/` holds every figure as PDF, PNG and SVG. The scripts in `src/plot/` carry the figure numbers, and each one redraws its figure there:

```bash
python src/plot/fig06_deconv_steps.py
```

`fig07_09_class_steps.py` draws Figures 7 and 9, and `fig10_example.py` also writes Table 2. Figures 2 and 3 are diagrams drawn in draw.io. Figures 1 and 5 show original photographs, which their scripts download from Zenodo on the first run (about 60 MB).

## Other configurations

These runs are not in the report, except where noted.

| Config | Run |
|---|---|
| `baseline_sharp` | frozen VLM on the in-focus photographs (Figure 1) |
| `train_c_real_lr5e-4_8k`, `train_e2_ctext` | training of the ablations `c_real` and `e2_ctext` (in the report) |
| `d_pixel`, `d_feature` | evaluation of the filters trained with the pixel and feature losses |
| `e_cd_feature`, `e1_cfeature`, `e2_cfeature`, `train_e1_cfeature`, `train_e2_cfeature` | combinations with the adapter trained by feature distillation |
| other `train_*` | shorter runs and other learning rates or LoRA ranks |
| `b_*_calibrated*` | (b) with the calibrated radius of each step |
| `b_*_smoke` | quick checks of (b) on three steps |
