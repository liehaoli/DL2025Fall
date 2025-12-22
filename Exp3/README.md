# Exp3

## Overview
This experiment contains code, notebooks, and outputs for **Experiment 3**.

- Notebooks are primarily authored in Jupyter.
- A script is provided to convert notebooks to a plain `.py` file for easier submission/review.

## Notebook conversion

Convert a notebook to a Python script (keeps cell structure as comments):

```bash
jupyter nbconvert --to script exp3.ipynb
```

If you want a cleaner Python-only export:

```bash
jupyter nbconvert --to python exp3.ipynb
```

> Tip: if your notebook name differs, replace `exp3.ipynb` with the actual filename.

## CUDA / cuDNN note

Training will run on CPU by default. To use a GPU, make sure:

- The **NVIDIA driver** is installed and compatible with your GPU.
- Your **PyTorch** build matches your installed **CUDA** version.
- **cuDNN** is available (most PyTorch CUDA wheels bundle cuDNN).

You can quickly sanity-check GPU availability in Python:

```python
import torch
print(torch.cuda.is_available())
print(torch.version.cuda)
```

## Files in this folder

### Scripts

- `exp3.py` — main script (typically generated from the notebook)
- `convert_to_py.sh` — helper script to convert notebooks (`nbconvert`)

### Logs / outputs

- `nohup.out` — stdout/stderr captured from background runs
- `train.log` — training log (if generated)
- `*.pt` / `*.pth` — saved model checkpoints (if generated)
