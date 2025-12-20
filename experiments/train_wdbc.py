"""
Training script for WDBC dataset
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.ahfe_generator import AHFEGenerator
from models.msad_discriminator import MSADDiscriminator
from models.losses import MSAGLoss
from data.loaders import load_wdbc, get_dataloader
from training.trainer import Trainer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

train_dataset, test_dataset, feature_dim = load_wdbc()
train_loader = get_dataloader(train_dataset, batch_size=32, shuffle=True)
test_loader = get_dataloader(test_dataset, batch_size=64, shuffle=False)

generator = AHFEGenerator(
    latent_dim=128, d_model=256, output_dim=feature_dim,
    n_heads=8, num_encoder_layers=3
)

discriminator = MSADDiscriminator(
    input_dim=feature_dim, embed_dim=256, T_max=10
)

print(f"Generator params: {sum(p.numel() for p in generator.parameters()):,}")
print(f"Discriminator params: {sum(p.numel() for p in discriminator.parameters()):,}")

loss_fn = MSAGLoss(lambda_gp=10.0)

trainer = Trainer(
    generator=generator, discriminator=discriminator,
    loss_fn=loss_fn, device=device,
    g_lr=1e-4, d_lr=1e-4, n_critic=5, early_stop_patience=50
)

best_state = trainer.train(
    train_loader=train_loader, test_loader=test_loader,
    epochs=100, eval_every=5
)

os.makedirs('results', exist_ok=True)
torch.save(best_state, 'results/wdbc_best.pth')
print(f"\nModel saved: results/wdbc_best.pth")
print(f"Best AUC: {best_state['auc']:.4f}")
