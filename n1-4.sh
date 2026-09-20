#!/bin/bash
source ~/.bashrc
conda init
conda activate LMD
CUDA_VISIBLE_DEVICES=0 python n1-4-0.25.py
