"""
AHFE Generator - Adaptive Hierarchical Feature Evolution Generator
"""

import torch
import torch.nn as nn


class PositionAwareRepresentation(nn.Module):
    """Position-aware high-dimensional feature representation module."""
    
    def __init__(self, latent_dim=128, d_model=256):
        super().__init__()
        self.linear1 = nn.Linear(latent_dim, d_model)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout1 = nn.Dropout(0.1)
        self.linear2 = nn.Linear(d_model, d_model)
        self.bn2 = nn.BatchNorm1d(d_model)
        self.dropout2 = nn.Dropout(0.1)
        self.position_embedding = nn.Parameter(torch.randn(1, d_model) * 0.02)
        
    def forward(self, z):
        h_norm = self.bn1(self.linear1(z))
        h_drop = self.dropout1(self.leaky_relu(h_norm))
        h_norm2 = self.bn2(self.linear2(h_drop))
        h_drop2 = self.dropout2(self.leaky_relu(h_norm2))
        h_pos = h_drop2 + self.position_embedding
        return h_pos.unsqueeze(1)


class FeatureEncoder(nn.Module):
    """Multi-layer transformer encoder for feature extraction."""
    
    def __init__(self, d_model=256, n_heads=8, dim_feedforward=512, num_layers=3):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=0.1, activation='gelu', batch_first=True, norm_first=False
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, norm=nn.LayerNorm(d_model)
        )
        
    def forward(self, h_0):
        return self.encoder(h_0)


class DualPathFusion(nn.Module):
    """Dual-path residual fusion for output generation."""
    
    def __init__(self, d_model=256, output_dim=30):
        super().__init__()
        self.path1 = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(d_model // 2, output_dim)
        )
        self.path2 = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, output_dim)
        )
        self.fusion_weight = nn.Parameter(torch.tensor(0.5))
        
    def forward(self, h_out):
        h = h_out.squeeze(1)
        out1 = self.path1(h)
        out2 = self.path2(h)
        w = torch.sigmoid(self.fusion_weight)
        return w * out1 + (1 - w) * out2


class AHFEGenerator(nn.Module):
    """AHFE Generator for tabular data generation."""
    
    def __init__(self, latent_dim=128, d_model=256, output_dim=30,
                 n_heads=8, dim_feedforward=512, num_encoder_layers=3):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.output_dim = output_dim
        
        self.position_aware = PositionAwareRepresentation(latent_dim, d_model)
        self.encoder = FeatureEncoder(d_model, n_heads, dim_feedforward, num_encoder_layers)
        self.fusion = DualPathFusion(d_model, output_dim)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, z):
        h_0 = self.position_aware(z)
        h_out = self.encoder(h_0)
        return self.fusion(h_out)
