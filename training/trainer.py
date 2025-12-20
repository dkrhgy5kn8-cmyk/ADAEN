"""
ADAEN Trainer
"""

import torch
import torch.optim as optim
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve
import time


class Trainer:
    def __init__(self, generator, discriminator, loss_fn, device,
                 g_lr=1e-4, d_lr=1e-4, n_critic=5, early_stop_patience=50):
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.loss_fn = loss_fn
        self.device = device
        self.n_critic = n_critic
        self.early_stop_patience = early_stop_patience
        
        self.g_optimizer = optim.Adam(generator.parameters(), lr=g_lr, betas=(0.5, 0.999))
        self.d_optimizer = optim.Adam(discriminator.parameters(), lr=d_lr, betas=(0.5, 0.999))
        
        self.best_auc = 0.0
        self.no_improve_count = 0
        self.history = {'d_loss': [], 'g_loss': [], 'auc': []}
    
    def train_epoch(self, train_loader):
        self.generator.train()
        self.discriminator.train()
        
        d_losses, g_losses = [], []
        
        for real_data, _ in train_loader:
            real_data = real_data.to(self.device)
            batch_size = real_data.size(0)
            t_real = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            
            for _ in range(self.n_critic):
                self.d_optimizer.zero_grad()
                z = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
                fake_data = self.generator(z)
                t_fake = self.discriminator.noise_reg.sample_timesteps(batch_size, self.device)
                
                d_loss, d_real, _ = self.loss_fn.discriminator_loss(
                    self.discriminator, real_data, fake_data, t_real, t_fake, self.device
                )
                d_loss.backward()
                self.d_optimizer.step()
                d_losses.append(d_loss.item())
            
            self.g_optimizer.zero_grad()
            z = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
            fake_data = self.generator(z)
            t_fake = self.discriminator.noise_reg.sample_timesteps(batch_size, self.device)
            g_loss = self.loss_fn.generator_loss(self.discriminator, fake_data, t_fake)
            g_loss.backward()
            self.g_optimizer.step()
            g_losses.append(g_loss.item())
            
            # TODO: implement adaptive diffusion update
            # self.discriminator.update_diffusion(d_real)
        
        return np.mean(d_losses), np.mean(g_losses)
    
    def evaluate(self, test_loader):
        self.discriminator.eval()
        all_scores, all_labels = [], []
        
        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(self.device)
                t = torch.zeros(features.size(0), dtype=torch.long, device=self.device)
                scores = self.discriminator(features, t=t, add_noise=False)
                all_scores.append(scores.cpu().numpy())
                all_labels.append(labels.numpy())
        
        all_scores = np.concatenate(all_scores).flatten()
        all_labels = np.concatenate(all_labels)
        
        auc1 = roc_auc_score(all_labels, all_scores)
        auc2 = roc_auc_score(all_labels, -all_scores)
        auc = max(auc1, auc2)
        
        final_scores = all_scores if auc1 > auc2 else -all_scores
        p, r, _ = precision_recall_curve(all_labels, final_scores)
        f1 = np.max(2 * (p * r) / (p + r + 1e-8))
        
        return auc, f1
    
    def train(self, train_loader, test_loader, epochs, eval_every=5):
        print(f"Training for {epochs} epochs...")
        start_time = time.time()
        
        for epoch in range(1, epochs + 1):
            d_loss, g_loss = self.train_epoch(train_loader)
            self.history['d_loss'].append(d_loss)
            self.history['g_loss'].append(g_loss)
            
            if epoch % eval_every == 0 or epoch == epochs:
                auc, f1 = self.evaluate(test_loader)
                self.history['auc'].append(auc)
                print(f"Epoch {epoch}: D_loss={d_loss:.4f}, G_loss={g_loss:.4f}, AUC={auc:.4f}, F1={f1:.4f}")
                
                if auc > self.best_auc:
                    self.best_auc = auc
                    self.best_state = {
                        'generator': self.generator.state_dict(),
                        'discriminator': self.discriminator.state_dict(),
                        'epoch': epoch, 'auc': auc, 'f1': f1
                    }
                    self.no_improve_count = 0
                else:
                    self.no_improve_count += eval_every
                
                if self.no_improve_count >= self.early_stop_patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        print(f"\nTraining complete! Best AUC: {self.best_auc:.4f}, Time: {(time.time()-start_time)/60:.1f}min")
        return self.best_state
