# E3-CTGNN: Equivariant Crystal Dual-Transformer Graph Neural Network for Crystal Material Property Prediction

This directory contains a fusion model for crystal property prediction. The model combines an E3NN encoder with a CTGNN-style encoder, concatenates their crystal-level features, and predicts the target with a small MLP.

## Files

- `main_fusion.py`: training and evaluation entry point.
- `fusion_model.py`: E3NN encoder, CTGNN encoder, and fusion MLP.
- `fusion_data.py`: CIF dataset loader and batch collation utilities.
- `e3nnmodel.py`: standalone E3-equivariant graph convolution model components.
- `model.py`: CTGNN/transformer-style graph model components.
- `plot_utils.py`: utilities for saving training curves.
- `train.bash`: example training script.
- `data/`: small example datasets with `id_prop.csv`, `atom_init.json`, and CIF files.

## Data Format

Each dataset directory should contain:

- `id_prop.csv`: one sample per line, formatted as `cif_id,target`.
- `atom_init.json`: atom feature initialization table.
- `<cif_id>.cif`: crystal structure files referenced by `id_prop.csv`.

The included `data/hoipband` and `data/jarvist_b` folders are small examples for checking the pipeline.

## Quick Start

Use your own Python environment with PyTorch, e3nn, pymatgen, NumPy, pandas, scikit-learn, and matplotlib installed.

```bash
conda activate <your-env>
cd <path-to-this-project>
pip install -r requirements.txt
python main_fusion.py --data-path data/hoipband --epochs 1 --batch-size 2 --workers 0 --device cpu
```

For GPU training, use a CUDA-enabled environment and pass a CUDA device such as `--device cuda:0`.

## Outputs

Training outputs are written to `--outdir`. The script saves metrics, checkpoints, test predictions, and training curve figures.
