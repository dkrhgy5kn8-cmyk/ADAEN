"""
Loss functions for ADAEN training
"""

import torch
import torch.autograd as autograd


def compute_gradient_penalty(discriminator, real_samples, fake_samples, 
                            t_real, t_fake, device, lambda_gp=10.0):
    """Compute gradient penalty for WGAN-GP."""
    batch_size = real_samples.size(0)
    
    alpha = torch.rand(batch_size, 1, device=device)
    x_hat = alpha * real_samples + (1 - alpha) * fake_samples
    x_hat.requires_grad_(True)
    
    alpha_t = alpha.squeeze()
    t_hat = (alpha_t * t_real.float() + (1 - alpha_t) * t_fake.float()).long()
    t_hat = torch.clamp(t_hat, 0, discriminator.noise_reg.T_max - 1)
    
    d_out = discriminator(x_hat, t=t_hat, add_noise=False)
    
    gradients = autograd.grad(
        outputs=d_out, inputs=x_hat,
        grad_outputs=torch.ones_like(d_out),
        create_graph=True, retain_graph=True, only_inputs=True
    )[0]
    
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    return lambda_gp * ((gradient_norm - 1) ** 2).mean()


class MSAGLoss:
    """Multi-Scale Adversarial Gradient Loss."""
    
    def __init__(self, lambda_gp=10.0):
        self.lambda_gp = lambda_gp
    
    def discriminator_loss(self, discriminator, real_data, fake_data,
                          t_real, t_fake, device):
        d_real = discriminator(real_data, t=t_real, add_noise=False)
        d_fake = discriminator(fake_data.detach(), t=t_fake, add_noise=True)
        
        wasserstein_d = -d_real.mean() + d_fake.mean()
        gp = compute_gradient_penalty(
            discriminator, real_data, fake_data,
            t_real, t_fake, device, self.lambda_gp
        )
        
        d_loss = wasserstein_d + gp
        return d_loss, d_real.mean().item(), d_fake.mean().item()
    
    def generator_loss(self, discriminator, fake_data, t_fake):
        d_fake = discriminator(fake_data, t=t_fake, add_noise=True)
        return -d_fake.mean()
