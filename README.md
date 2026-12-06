# BCPHM-MDA

BCPHM-MDA predicts miRNA–disease associations using a ternary relation-aware graph model, parallel graph and hypergraph channels, and adaptive hard-sample mining.

This repository provides the BCPHM-MDA model, training and evaluation code. The launcher selects the 512-dimensional, eight-head configuration for disease-frequency-aware five-fold cross-validation.

## Environment

Install mutually compatible PyTorch and DGL builds for your platform and CUDA version, then install the remaining dependencies with python -m pip install -r requirements.txt. The archived drivers use CUDA device 0 by default. End-to-end training and reproduction of the manuscript tables have not been verified for this release.

## Data layout

Place the input data next to the repository. Dataset files are supplied separately.

    dataset/
      3.2/ or 4/
        mi_final.csv
        di_final.csv
        MDA.csv
      lncRNA/
        3.2/ or 4/
          6-lncRNA_disease_association_matrix.csv
          6-miRNA_lncRNA_association_matrix.csv
        data4 similarity network/
          LCS.csv

## Run

    python run_main.py --dataset 3.2
    python run_main.py --dataset 4.0
