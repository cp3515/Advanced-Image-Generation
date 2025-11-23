#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 09:48:44 2025

@author: chloepupaiboon
"""

import torch
import matplotlib.pyplot as plt
import numpy as np

# =====================================================
# DIFFUSION MODEL GENERATION
# =====================================================

def generate_samples_diffusion(model, device, num_samples=10, diffusion_steps=1000, img_size=(3, 32, 32)):
    """
    Generate samples using reverse diffusion process
    
    Args:
        model: trained DiffusionUNet model
        device: 'cpu' or 'cuda'
        num_samples: number of samples to generate
        diffusion_steps: number of denoising steps
        img_size: image size tuple (C, H, W)
    
    Returns:
        samples: generated images tensor
    """
    model.eval()
    
    with torch.no_grad():
        # Start from random noise
        x = torch.randn(num_samples, *img_size).to(device)
        
        # Reverse diffusion
        for t in reversed(range(diffusion_steps)):
            t_batch = torch.full((num_samples,), t, device=device, dtype=torch.long)
            
            # Predict noise
            predicted_noise = model(x, t_batch)
            
            # Compute coefficients
            alpha = model.alphas[t]
            alpha_bar = model.alphas_cumprod[t]
            beta = model.betas[t]
            
            # Denoise
            if t > 0:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)
            
            x = (1 / torch.sqrt(alpha)) * (
                x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * predicted_noise
            ) + torch.sqrt(beta) * noise
        
        # Clamp to valid range
        x = x.clamp(0, 1)
    
    return x


# =====================================================
# ENERGY-BASED MODEL GENERATION
# =====================================================

def generate_samples_energy(model, device, num_samples=10, img_size=(3, 32, 32), 
                           num_steps=100, step_size=10.0, noise_scale=0.005):
    """
    Generate samples from energy model using Langevin dynamics
    
    Args:
        model: trained EnergyModel
        device: 'cpu' or 'cuda'
        num_samples: number of samples to generate
        img_size: image size tuple (C, H, W)
        num_steps: number of Langevin steps
        step_size: step size for gradient descent
        noise_scale: noise scale
    
    Returns:
        samples: generated images tensor
    """
    model.eval()
    
    # Start from random noise
    x = torch.rand(num_samples, *img_size).to(device)
    x.requires_grad_(True)
    
    # Langevin dynamics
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
    
    samples = x.detach()
    
    return samples


# =====================================================
# UTILITY FUNCTIONS
# =====================================================

def plot_image_grid(images, nrow=None, title="Generated Samples"):
    """
    Plot a grid of images
    
    Args:
        images: numpy array of shape (N, C, H, W) with values in [0, 1]
        nrow: number of images per row
        title: plot title
    """
    n, c, h, w = images.shape
    
    if nrow is None:
        nrow = int(np.ceil(np.sqrt(n)))
    
    nrows = int(np.ceil(n / nrow))
    
    # Create figure
    fig, axes = plt.subplots(nrows, nrow, figsize=(nrow * 2, nrows * 2))
    if nrows == 1 and nrow == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    elif nrow == 1:
        axes = axes.reshape(-1, 1)
    
    for idx in range(n):
        row = idx // nrow
        col = idx % nrow
        
        img = images[idx]
        
        # Convert to HWC format
        if c == 3:
            img = np.transpose(img, (1, 2, 0))
        else:
            img = img.squeeze()
        
        axes[row, col].imshow(img, cmap='gray' if c == 1 else None)
        axes[row, col].axis('off')
    
    # Hide remaining axes
    for idx in range(n, nrows * nrow):
        row = idx // nrow
        col = idx % nrow
        axes[row, col].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def images_to_grid(images, nrow=None):
    """
    Convert images to a single grid image (for API response)
    
    Args:
        images: numpy array of shape (N, C, H, W) with values in [0, 1]
        nrow: number of images per row
    
    Returns:
        grid: single image as numpy array
    """
    n, c, h, w = images.shape
    
    if nrow is None:
        nrow = int(np.ceil(np.sqrt(n)))
    
    nrows = int(np.ceil(n / nrow))
    
    # Create empty grid
    grid = np.zeros((c, h * nrows, w * nrow))
    
    for idx in range(n):
        row = idx // nrow
        col = idx % nrow
        grid[:, row*h:(row+1)*h, col*w:(col+1)*w] = images[idx]
    
    # Convert to HWC format, 0-255 range
    grid = np.transpose(grid, (1, 2, 0))
    grid = (grid * 255).astype(np.uint8)
    
    if c == 1:
        grid = grid.squeeze()
    
    return grid


# =====================================================
# KEEP YOUR EXISTING GENERATION FUNCTIONS FROM MODULE 6
# =====================================================

# TODO: Keep your existing functions here:
# - generate_samples_vae(...)
# - generate_samples_gan(...)
# etc.