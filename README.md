# BCPHM-MDA

Research code associated with **Cascade-Parallel Learning and Hard-sample Mining for miRNA-Disease Association Prediction**.

## Current snapshot

This repository preserves the source snapshot from `4-42.zip`. The model and training scripts have not been changed during repository preparation. This is a working research version: some configurations may belong to tuning or ablation experiments, and correspondence with the manuscript's final reported results has not yet been verified. This upload is not a validated reproduction release.

## Main files

| File | Role |
| --- | --- |
| `model.py` | Model construction, sequential/parallel processing, adaptive fusion and losses |
| `layer.py` | Neural network layers |
| `heterogeneous_dynamic_gcn.py` | Dynamic heterogeneous graph convolution |
| `load_data.py` | Data loading, graph construction and instance generation |
| `Metapath_Augmentation.py` | Meta-path augmentation |
| `difficulty_measurement.py` | Five-dimensional sample difficulty scoring |
| `adaptive_sampling_enhanced.py` | Adaptive sampling |
| `trifusion_cv_methods.py` | Cross-validation utilities |
| `cv_only_fixed_main.py` | Training and evaluation functions |
| `args.py` | Shared argument definitions |
| `n1-0.25.py`, `n1-4-0.25.py`, `n3-0.25.py`, `n3-4-0.25.py` | Original experiment drivers |
| `optimization_modules.py`, `stage3_moderate_optimized.py` | Additional optimization components |

The experiment drivers override settings in `args.py`; review the selected driver before starting a run. `cv_only_fixed_main.py` primarily defines training functions and is not documented here as a standalone command-line entry point.

## Environment

The manuscript reports Python 3.8.20, PyTorch 2.1.0 and CUDA 12.1. A complete tested environment lock file is not available in this snapshot. Imported third-party packages include PyTorch, DGL, NumPy, pandas, SciPy, scikit-learn, imbalanced-learn, matplotlib, seaborn, tqdm and OpenCV. Choose DGL/PyTorch/CUDA builds that are compatible with each other; no installation or GPU training has been validated for this upload.

`config_validator` is an optional import guarded by `ImportError`; it is absent from the archive.

## Data layout

The source reads datasets relative to the working directory. With the working directory set to this repository, it expects a sibling `../dataset/` directory, including:

```text
../dataset/
  <dataset>/
    mi_final.csv
    di_final.csv
    MDA.csv
  lncRNA/
    <dataset>/
      6-lncRNA_disease_association_matrix.csv
      6-miRNA_lncRNA_association_matrix.csv
    data4 similarity network/
      LCS.csv
```

Dataset files are not included in `4-42.zip` and are not included in this repository. Identifier ordering, preprocessing provenance and train/test isolation must be checked before interpreting results.

## Original launch example

After restoring compatible dependencies and the expected data, the original `n1.sh` launcher runs:

```bash
python n1-0.25.py
```

This invokes an experiment driver rather than a minimal smoke test and may launch multiple costly training configurations. The included shell scripts assume an existing Conda environment named `LMD` and GPU availability. They are retained as historical launch scripts, not a portable installation guide.

## Validation status and provenance

- All 17 Python source files passed syntax parsing during repository preparation; imports, training and numerical correctness have not been tested.
- Historical `transformer_512dim_results_*.json` files are preserved as supplied. They are not newly reproduced results or proof of correspondence to the paper's final tables.
- Byte-level source hashes are recorded in `SOURCE_MANIFEST.json`.
- Python caches and large Slurm console logs were omitted. The original local archive remains unchanged.
- Loss behavior, ablation switches, fold-specific preprocessing, sampling, and manuscript/result consistency remain to be audited.

## 中文说明

本仓库先保存 `4-42.zip` 中的现有实验代码。整体框架与论文对应，但可能包含调参或消融版本，尚未确认每项配置与投稿结果一一对应。本次仅整理仓库和说明文档，没有修改模型逻辑，也没有重新运行实验。数据文件需另行恢复，不能将本仓库视为开箱即用或已完成复现的最终发布版。

## Reuse

No new software license is assigned in this snapshot. Existing source notices remain unchanged; ownership and third-party licensing should be reviewed before a public release.
