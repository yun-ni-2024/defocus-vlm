# Reading Text Through Real Defocus Blur with a Vision-Language Model

CSC2529 Computational Imaging (Fall 2026) course project. Yun Ni, Jing-Wei Chen.

A frozen vision-language model (Qwen2-VL-2B) reads random character strings in real defocused photographs of the Helsinki Deblur Challenge 2021 (HDC2021). The pipeline has two slots: slot 1 restores the photograph, slot 2 adapts the vision encoder. The five methods of the report fill them as follows.

| Report method | Slot 1 (deblur filter) | Slot 2 (vision encoder) | Evaluation config | Training config | Final checkpoint |
|---|---|---|---|---|---|
| (a) Frozen | none | original | `baseline_a` | none | none |
| (b) Deconvolution | Wiener, ADMM-TV, DPIR or RAM | original | `b_wiener`, `b_admm_tv`, `b_dpir`, `b_ram` | none | none |
| (c) Learned Wiener | learned Wiener | original | `d_text` | `train_d_text_2k` | `assets/d_text/params.json` (iteration 1500) |
| (d) Adapted encoder | none | LoRA | `c_real_text` | `train_c_real_text_8k` | `assets/c_real_text/adapter/` (iteration 6000) |
| (e) Hybrid | learned Wiener of (c) | LoRA trained on its output | `e1_ctext` | `train_e1_ctext` | `assets/e1_ctext/adapter/` (iteration 3000) |

**Note on (c) and (d).** During the project the adapted encoder was method (c) and the learned Wiener filter method (d), and the file names keep these letters. The report swaps the two, so that the learned Wiener filter comes right after the fixed deconvolution of (b) it builds on. Hence `d_*` files belong to the report's (c) Learned Wiener and `c_*` files to its (d) Adapted encoder.

The ablations of the report use `train_d_pixel` and `train_d_feature` (training loss of the filter), `c_real` (feature distillation for the encoder), `e_cd_text` (chained parts) and `e2_ctext` (a new filter for the adapter of (d)).

### Other configurations

Every other config in `configs/` belongs to a run that the report does not show, or only mentions:

- `baseline_sharp`: the frozen VLM on the in-focus photographs, the ceiling for every method (result in `assets/results/`).
- `c_real`, `train_c_real*`: the adapter of (d) trained by feature distillation instead of the text loss, with its learning-rate and rank-32 variants; the report's ablation of the encoder's loss (result in `assets/results/`).
- `train_c_real_text`, `train_c_real_text_lr1e-3`, `train_c_real_text_lr1e-4`: the 3000-iteration learning-rate comparison for (d); the best rate was run for 8000 iterations as `train_c_real_text_8k`.
- `train_d_text`: the first, 500-iteration run of (c). `train_d_pixel*` and `train_d_feature*` (with `d_pixel`, `d_feature`): the filter trained with the pixel and feature losses, the report's loss ablation (training records in `assets/d_pixel/` and `assets/d_feature/`, not run on the test set).
- `e_cd_feature`, `e1_cfeature`, `e2_cfeature`: the three ways of combining the two slots with the feature-distillation adapter instead of the text-loss one (results in `assets/results/`); they lead to the same conclusion as the text-loss versions in the report.
- `b_*_calibrated`, `b_wiener_calibrated_retuned`: (b) with the radius calibrated per defocus step instead of estimated from the photograph; dropped, since every method may use only the photograph itself at test time (no saved results).
- `b_*_smoke`: quick checks of (b) on steps 0, 7 and 19.

## 1. View the reported results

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

## 2. Rerun the evaluation

Use Linux with Python 3.11 and an NVIDIA GPU with bfloat16 support. The HDC2021 test set is about **13.3 GB to download and 16 GB after extraction**; allow extra space for temporary archives, packages and model weights. Follow the [setup guide](docs/reproduce.md) to install the dependencies, download the test set and Qwen, and prepare the adapters and the radius cache. Then evaluate a method with its config:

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

## 3. Retrain the learned methods

Training also needs the HDC2021 training set (about 50 GB) and the estimated radius of every training photograph, after the setup of Section 2:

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

## 4. Rebuild the report figures

The scripts in `report/figs/` draw every figure of the report from `assets/` (run them from `report/`, e.g. `python figs/class_steps.py`). `teaser.py` and `dataset.py` also need the original photographs they show (folders set by `HDC_TEST` and `HDC_PAIRS`).
