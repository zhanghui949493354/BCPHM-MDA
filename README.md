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

Install compatible versions of [PyTorch](https://pytorch.org/get-started/previous-versions/), [DGL](https://www.dgl.ai/pages/start.html), and torchdata for your platform. Then install the remaining dependencies:

```sh
python -m pip install -r requirements.txt
```

## Run

From the repository root, choose the command for your dataset:

```sh
python code/run_main.py --dataset 3.2
python code/run_main.py --dataset 4.0
```

The trainer writes checkpoints and metrics under `code/result/`. Expected final outputs include `final_predictions.npz`, `cv_training_summary.json`, and `model_index.json`.

Local checks loaded both complete datasets and constructed their graphs. A reduced CPU run completed two folds and saved its outputs. Full reproduction of the manuscript tables has not been verified.
