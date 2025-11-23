#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 09:48:23 2025

@author: chloepupaiboon
"""

import torch
import torch.nn.functional as F

# =====================================================
# DIFFUSION MODEL TRAINING
# =====================================================

def train_diffusion(model, data_loader, optimizer, device='cpu', epochs=10):
    """
    Train a diffusion model using denoising objective
    
    Args:
        model: DiffusionUNet model
        data_loader: DataLoader with training data
        optimizer: PyTorch optimizer
        device: 'cpu' or 'cuda'
        epochs: number of training epochs
    
    Returns:
        model: trained model
    """
    model = model.to(device)
    model.train()
    
    num_timesteps = model.num_timesteps
    
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        
        for batch_idx, (data, _) in enumerate(data_loader):
            data = data.to(device)
            batch_size = data.shape[0]
            
            # Sample random timesteps
            t = torch.randint(0, num_timesteps, (batch_size,), device=device)
            
            # Sample noise
            noise = torch.randn_like(data)
            
            # Add noise to images (forward diffusion)
            sqrt_alpha_bar = model.sqrt_alphas_cumprod[t][:, None, None, None]
            sqrt_one_minus_alpha_bar = model.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
            x_t = sqrt_alpha_bar * data + sqrt_one_minus_alpha_bar * noise
            
            # Predict noise
            predicted_noise = model(x_t, t)
            
            # Compute loss (MSE between predicted and actual noise)
            loss = F.mse_loss(predicted_noise, noise)
            
            # Optimization step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(data_loader)}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{epochs} completed. Average Loss: {avg_loss:.4f}")
    
    return model


# =====================================================
# ENERGY-BASED MODEL TRAINING
# =====================================================

def langevin_sampling(model, x_init, device, num_steps=60, step_size=10.0, noise_scale=0.005):
    """
    Langevin dynamics to sample from the energy model
    x_{t+1} = x_t - step_size * ∇_x E(x_t) + noise
    
    Args:
        model: Energy model
        x_init: initial samples
        device: 'cpu' or 'cuda'
        num_steps: number of Langevin steps
        step_size: step size for gradient descent
        noise_scale: noise scale for stochasticity
    
    Returns:
        samples: generated samples
    """
    x = x_init.clone().detach().requires_grad_(True)
    
    for _ in range(num_steps):
        # Compute energy
        energy = model(x).sum()
        
        # Compute gradient with respect to input
        energy.backward()
        
        # Langevin update
        with torch.no_grad():
            x.data -= step_size * x.grad + noise_scale * torch.randn_like(x)
            # Clamp to valid image range
            x.data.clamp_(0, 1)
        
        # Reset gradients
        x.grad.zero_()
    
    return x.detach()


def train_energy(model, data_loader, optimizer, device='cpu', epochs=10):
    """
    Train an energy-based model using contrastive divergence
    
    Args:
        model: EnergyModel
        data_loader: DataLoader with training data
        optimizer: PyTorch optimizer
        device: 'cpu' or 'cuda'
        epochs: number of training epochs
    
    Returns:
        model: trained model
    """
    model = model.to(device)
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        
        for batch_idx, (data, _) in enumerate(data_loader):
            data = data.to(device)
            
            # Positive phase: compute energy on real data
            real_energy = model(data).mean()
            
            # Negative phase: sample from model using Langevin dynamics
            fake_init = torch.rand_like(data)
            fake_data = langevin_sampling(model, fake_init, device)
            fake_energy = model(fake_data).mean()
            
            # Loss: push down energy of real data, push up energy of fake data
            loss = real_energy - fake_energy
            
            # Optimization step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(data_loader)}, "
                      f"Loss: {loss.item():.4f}, Real Energy: {real_energy.item():.4f}, "
                      f"Fake Energy: {fake_energy.item():.4f}")
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{epochs} completed. Average Loss: {avg_loss:.4f}")
    
    return model


# =====================================================
# KEEP YOUR EXISTING TRAINING FUNCTIONS FROM MODULE 6
# =====================================================

# TODO: Keep your existing functions here:
# - train_fcnn(...)
# - train_cnn(...)
# - train_vae(...)
# - train_gan(...)
# etc.