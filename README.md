# BCPHM-MDA

BCPHM-MDA predicts miRNA–disease associations using a ternary relation-aware graph model, parallel graph and hypergraph channels, and adaptive hard-sample mining.

This repository provides the BCPHM-MDA model, training and evaluation code. The launcher selects the 512-dimensional, eight-head configuration for disease-frequency-aware five-fold cross-validation.

## Quick start

Clone the repository and enter its root directory. The processed input matrices are included in [data/](data/README.md).

```sh
git clone --branch main https://github.com/zhanghui949493354/BCPHM-MDA.git
cd BCPHM-MDA
```

## Installation

### Windows x64 with CPU

The combination below was used for local checks with Python 3.12, PyTorch 2.3.0, and DGL 2.2.1. Create a virtual environment and run the commands from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.3.0 dgl==2.2.1 torchdata==0.7.1 numpy==1.26.4
.\.venv\Scripts\python.exe -m pip install scipy==1.13.1 pandas==2.2.3 scikit-learn==1.5.2 imbalanced-learn==0.12.4 opencv-python-headless==4.11.0.86 seaborn==0.13.2 matplotlib tqdm
.\.venv\Scripts\python.exe -c "import torch, dgl, cv2, imblearn; print(torch.__version__, dgl.__version__)"
```

On other platforms or for CUDA, install mutually compatible builds using the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/) and the [DGL installation guide](https://www.dgl.ai/pages/start.html). Check the DGL release's supported PyTorch and torchdata versions before installing the remaining packages with `python -m pip install -r requirements.txt`. The training code uses CUDA device 0 when PyTorch detects CUDA and otherwise uses the CPU.

## Run

Choose one dataset. Run these commands from the repository root in the Windows environment above.

```powershell
# HMDD v3.2
.\.venv\Scripts\python.exe code/run_main.py --dataset 3.2

# HMDD v4.0
.\.venv\Scripts\python.exe code/run_main.py --dataset 4.0
```

On other platforms, run the same commands with your environment's Python executable. The launcher runs disease-frequency-aware five-fold cross-validation. Full training can take substantially longer on CPU.

The trainer writes checkpoints and metrics under `code/result/`. Expected final outputs include `final_predictions.npz`, `cv_training_summary.json`, and `model_index.json`.

Local checks loaded both complete datasets and constructed their graphs. A reduced CPU run completed two folds and saved its outputs. Full reproduction of the manuscript tables has not been verified.
