# ADAEN - Adaptive Diffusion Adversarial Evolution Network

Anomaly detection framework for tabular data using GAN-based approach with diffusion enhancement.

## Structure

```
ADAEN/
├── models/
│   ├── ahfe_generator.py      # Generator network
│   ├── msad_discriminator.py  # Discriminator network
│   └── losses.py              # Loss functions
├── data/
│   └── loaders.py             # Dataset loaders
├── training/
│   └── trainer.py             # Training utilities
├── experiments/
│   └── train_wdbc.py          # WDBC experiment
└── results/
```

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

```bash
python experiments/train_wdbc.py
```

## Datasets

- WDBC (30 features)
- SpamBase (57 features) 
- Arrhythmia (279 features)

## Citation

If you use this code, please cite our paper.
