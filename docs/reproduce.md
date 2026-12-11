# Set Up Local Evaluation

From the extracted project folder, use Linux with internet access, Python 3.11 with the `venv` module, and an NVIDIA GPU with a driver compatible with the installed PyTorch CUDA build. The evaluation configs use bfloat16. Run the commands from the folder containing `README.md` and `scripts/`. The HDC2021 test set is about **13.3 GB to download and 16 GB after extraction**. Allow additional disk space for a temporary archive, Python packages, and model weights. [Section 1 of the README](../README.md#1-verify-the-reported-results) shows how to inspect the saved results without these downloads.

## One-time setup on your own machine

```bash
export DEFOCUS_ROOT="$HOME/defocus-repro"
mkdir -p "$DEFOCUS_ROOT"
python3.11 -m venv "$DEFOCUS_ROOT/venv"
source "$DEFOCUS_ROOT/venv/bin/activate"
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "A CUDA GPU with bfloat16 support is required"; print(torch.cuda.get_device_name(0))'

export HF_HOME="$DEFOCUS_ROOT/models/hf_home"
export TORCH_HOME="$DEFOCUS_ROOT/models/torch_home"
python scripts/download_hdc.py test

python - <<'PYTHON'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["DEFOCUS_ROOT"])
snapshot_download(
    "Qwen/Qwen2-VL-2B-Instruct",
    revision="895c3a49bc3fa70a340399125c650a463535e71c",
    local_dir=str(root / "models" / "Qwen2-VL-2B-Instruct"),
)
PYTHON
```

The download script extracts the data to `$DEFOCUS_ROOT/data/hdc2021/test/`. The evaluator uses that location automatically. Run the evaluation commands below in the same terminal. For an existing copy of HDC2021, skip the dataset download and place or symlink its `test/` folder at that same location. It should directly contain the `steps_0_to_4/`, `steps_5_to_9/`, `steps_10_to_14/`, and `steps_15_to_19/` folders.

Check that the loader sees all 800 test samples from the project folder:

```bash
python -c 'from src.data.hdc import test_samples; n = len(test_samples()); assert n == 800, f"Expected 800 test images, found {n}"; print(f"{n} test images found")'
```

If you open a new terminal, set the same `DEFOCUS_ROOT`, activate its virtual environment, and set `HF_HOME` and `TORCH_HOME` again.

(a) Frozen and (b) Wiener can run after this setup. DPIR and RAM also download their own pretrained weights on first use. For (d) Adapted encoder and (e) Hybrid, copy the included adapters into the locations specified by their evaluation configs. For (c) Learned Wiener and (e) Hybrid, generate the shared radius cache first. The method letters follow the report; see the table in the [README](../README.md).

```bash
python - <<'PYTHON'
import os
from pathlib import Path
from shutil import copytree
import yaml

root = Path(os.environ["DEFOCUS_ROOT"])
for name in ("c_real_text", "e1_ctext"):
    cfg = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    adapter = Path(f"assets/{name}/adapter")
    weights = adapter / "adapter_model.safetensors"
    if not (adapter / "adapter_config.json").is_file() or not weights.is_file() or weights.stat().st_size < 1024:
        raise SystemExit(f"Missing adapter files or Git LFS pointer in {adapter}")
    copytree(adapter, root / cfg["model"]["lora"], dirs_exist_ok=True)
PYTHON

python scripts/estimate_radii.py test cache/radii_test_psf_backup.json --estimator psf_backup --workers 4
```

Return to the [README](../README.md#2-rerun-the-pipeline) for the evaluation commands.
