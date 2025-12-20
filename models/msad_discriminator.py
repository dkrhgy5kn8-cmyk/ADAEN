"""
MSAD Discriminator - Multi-Scale Adaptive Diffusion Discriminator
"""

import torch
import torch.nn as nn
import math


class NoiseScheduler(nn.Module):
    """Diffusion noise scheduler with adaptive control."""
    
    def __init__(self, T_max=10, beta_start=0.0001, beta_end=0.02, schedule='linear'):
        super().__init__()
        self.T_max = T_max
        self.beta_start = beta_start
        self.beta_end = beta_end
        
        if schedule == 'linear':
            betas = torch.linspace(beta_start, beta_end, T_max)
        else:
            t = torch.arange(T_max)
            betas = beta_start + (1 - torch.cos(math.pi * t / (2 * T_max))) * (beta_end - beta_start)
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('p_new', torch.tensor(1.0))
    
    def add_noise(self, x_0, t):
        batch_size = x_0.size(0)
        alpha_bar = self.alphas_cumprod[t].view(batch_size, 1)
        epsilon = torch.randn_like(x_0)
        return torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1 - alpha_bar) * epsilon
    
    def sample_timesteps(self, batch_size, device):
        t_max_eff = max(1, int(self.p_new.item() * self.T_max))
        return torch.randint(0, t_max_eff, (batch_size,), device=device)
    
    def update_p(self, R_real, tau=0.6, C=0.01):
        if isinstance(R_real, float):
            R_real = torch.tensor(R_real, device=self.p_new.device)
        diff = R_real - tau
        sign_val = 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)
        self.p_new = torch.clamp(self.p_new + sign_val * C, 0.0, 1.0)


class ConditionFusion(nn.Module):
    """Diffusion-conditional feature fusion."""
    
    def __init__(self, input_dim, embed_dim=256, T_max=10):
        super().__init__()
        self.step_embedding = nn.Embedding(T_max, embed_dim)
        self.input_proj = nn.Linear(input_dim, embed_dim)
        
    def forward(self, x_t, t):
        x_proj = self.input_proj(x_t)
        e_t = self.step_embedding(t)
        return x_proj + e_t


class Classifier(nn.Module):
    """Hierarchical compression classifier."""
    
    def __init__(self, embed_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, embed_dim // 2)
        self.act1 = nn.LeakyReLU(0.2)
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(embed_dim // 2, embed_dim // 4)
        self.act2 = nn.LeakyReLU(0.2)
        self.drop2 = nn.Dropout(0.3)
        self.fc_out = nn.Linear(embed_dim // 4, 1)
        
    def forward(self, h):
        z_1 = self.fc1(h)
        a_1 = self.drop1(self.act1(z_1))
        z_2 = self.fc2(a_1)
        a_2 = self.drop2(self.act2(z_2))
        return self.fc_out(a_2)


class MSADDiscriminator(nn.Module):
    """MSAD Discriminator for anomaly detection."""
    
    def __init__(self, input_dim=30, embed_dim=256, T_max=10,
                 beta_start=0.0001, beta_end=0.02, schedule='linear'):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        
        self.noise_reg = NoiseScheduler(T_max, beta_start, beta_end, schedule)
        self.fusion = ConditionFusion(input_dim, embed_dim, T_max)
        self.compression = Classifier(embed_dim)
        
    def forward(self, x, t=None, add_noise=True):
        batch_size = x.size(0)
        device = x.device
        
        if t is None:
            t = self.noise_reg.sample_timesteps(batch_size, device)
        
        if add_noise:
            x_t = self.noise_reg.add_noise(x, t)
        else:
            x_t = x
        
        h = self.fusion(x_t, t)
        return self.compression(h)
    
    def update_diffusion(self, R_real, tau=0.6, C=0.01):
        self.noise_reg.update_p(R_real, tau, C)
