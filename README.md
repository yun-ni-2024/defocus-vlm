# Reading Text Through Real Defocus Blur with a Vision-Language Model

CSC2529 Computational Imaging (Fall 2026) course project. Yun Ni, Jing-Wei Chen.

## 1. Verify the Reported Results

From the folder containing this README, view the saved test results for Methods A–E across 20 defocus steps (0–19). These commands display existing results without rerunning inference.

### Overall character accuracy

```bash
# Method A — Frozen Qwen
cat assets/results/baseline_a/summary.csv

# Method B — Wiener
cat assets/results/b_wiener/summary.csv
# Method B — ADMM-TV
cat assets/results/b_admm_tv/summary.csv
# Method B — DPIR
cat assets/results/b_dpir/summary.csv
# Method B — RAM
cat assets/results/b_ram/summary.csv

# Method C — Adapted encoder
cat assets/results/c_real_text/summary.csv

# Method D — Learned Wiener
cat assets/results/d_text/summary.csv

# Method E — Hybrid
cat assets/results/e1_ctext/summary.csv
```

### Digit accuracy

```bash
# Method A — Frozen Qwen
cat results/digits/baseline_a.csv

# Method B — Wiener
cat results/digits/b_wiener.csv
# Method B — ADMM-TV
cat results/digits/b_admm_tv.csv
# Method B — DPIR
cat results/digits/b_dpir.csv
# Method B — RAM
cat results/digits/b_ram.csv

# Method C — Adapted encoder
cat results/digits/c_real_text.csv

# Method D — Learned Wiener
cat results/digits/d_text.csv

# Method E — Hybrid
cat results/digits/e1_ctext.csv
```

## 2. Rerun the Pipeline

From the extracted project folder, use Linux with Python 3.11 and an NVIDIA GPU with a driver compatible with PyTorch. The HDC2021 test set is about **13.3 GB to download and 16 GB after extraction**. Allow extra disk space for temporary archives, packages, and model weights. Section 1 shows how to view the saved results.

### Download the dataset and set up the environment

Follow the [local setup guide](docs/reproduce.md) to install dependencies, download HDC2021 and Qwen, and prepare any checkpoints or caches required by your method.

### Run the evaluation

```bash
# Method A — Frozen Qwen
python scripts/evaluate.py configs/baseline_a.yaml

# Method B — Wiener
python scripts/evaluate.py configs/b_wiener.yaml
# Method B — ADMM-TV
python scripts/evaluate.py configs/b_admm_tv.yaml
# Method B — DPIR
python scripts/evaluate.py configs/b_dpir.yaml
# Method B — RAM
python scripts/evaluate.py configs/b_ram.yaml

# Method C — Adapted encoder
python scripts/evaluate.py configs/c_real_text.yaml

# Method D — Learned Wiener
python scripts/evaluate.py configs/d_text.yaml

# Method E — Hybrid
python scripts/evaluate.py configs/e1_ctext.yaml
```

### View letter and digit accuracy

The evaluator reports overall character accuracy. To get separate letter and digit scores, copy the path printed after `run folder:` and use it in place of `/path/to/new/run`:

```bash
python results/score_classes.py "/path/to/new/run"
```

Open [`results/letters/`](results/letters/) or [`results/digits/`](results/digits/) and look for the CSV named after your run folder.
