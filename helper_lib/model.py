#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 09:35:41 2025

@author: chloepupaiboon
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# =====================================================
# ENERGY-BASED MODEL
# =====================================================

class EnergyModel(nn.Module):
    """Energy-Based Model for CIFAR-10"""
    
    def __init__(self, input_channels=3):
        super(EnergyModel, self).__init__()
        
        # Convolutional layers to extract features
        self.conv1 = nn.Conv2d(input_channels, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1, stride=2)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1, stride=2)
        self.conv4 = nn.Conv2d(256, 256, 3, padding=1, stride=2)
        
        # Global average pooling and final energy output
        self.fc = nn.Linear(256, 1)
        
    def forward(self, x):
        """
        Forward pass returns scalar energy for each sample
        Lower energy = more likely to be real data
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        
        # Global average pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        
        # Output energy (scalar)
        energy = self.fc(x)
        return energy


# =====================================================
# DIFFUSION MODEL COMPONENTS
# =====================================================

class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal time embeddings for diffusion models"""
    
    def __init__(self, dim, max_period=10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        
        # Compute frequencies
        embeddings = math.log(self.max_period) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        
        # Compute embeddings
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time embedding"""
    
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()
    
    def forward(self, x, t_emb):
        residual = self.residual_conv(x)
        
        # First conv block
        h = self.conv1(x)
        h = self.norm1(h)
        
        # Add time embedding
        h += self.time_mlp(t_emb)[:, :, None, None]
        h = F.relu(h)
        
        # Second conv block
        h = self.conv2(h)
        h = self.norm2(h)
        h = F.relu(h)
        
        return h + residual


class DiffusionUNet(nn.Module):
    """UNet architecture for diffusion models"""
    
    def __init__(self, input_channels=3, time_emb_dim=64):
        super().__init__()
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.ReLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim)
        )
        
        # Encoder (downsampling)
        self.down1 = ResidualBlock(input_channels, 64, time_emb_dim)
        self.down2 = ResidualBlock(64, 128, time_emb_dim)
        self.down3 = ResidualBlock(128, 256, time_emb_dim)
        
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = ResidualBlock(256, 256, time_emb_dim)
        
        # Decoder (upsampling) - FIXED: match channels properly
        self.up1 = nn.ConvTranspose2d(256, 256, 2, stride=2)
        self.up_block1 = ResidualBlock(512, 256, time_emb_dim)  # 256 + 256 = 512
        
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up_block2 = ResidualBlock(256, 128, time_emb_dim)  # 128 + 128 = 256
        
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up_block3 = ResidualBlock(128, 64, time_emb_dim)   # 64 + 64 = 128
        
        # Output layer
        self.out = nn.Conv2d(64, input_channels, 1)
        
        # Store diffusion parameters
        self.num_timesteps = 1000
        self.register_buffer('betas', torch.linspace(1e-4, 0.02, self.num_timesteps))
        self.register_buffer('alphas', 1.0 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - self.alphas_cumprod))
    
    def forward(self, x, t):
        # Time embedding
        t_emb = self.time_mlp(t)
        
        # Encoder
        d1 = self.down1(x, t_emb)        # 64 channels
        d1_pool = self.pool(d1)
        
        d2 = self.down2(d1_pool, t_emb)  # 128 channels
        d2_pool = self.pool(d2)
        
        d3 = self.down3(d2_pool, t_emb)  # 256 channels
        d3_pool = self.pool(d3)
        
        # Bottleneck
        b = self.bottleneck(d3_pool, t_emb)  # 256 channels
        
        # Decoder with skip connections (concatenate along channel dimension)
        u1 = self.up1(b)                     # 256 channels
        u1 = torch.cat([u1, d3], dim=1)      # 256 + 256 = 512 channels
        u1 = self.up_block1(u1, t_emb)       # -> 256 channels
        
        u2 = self.up2(u1)                    # 128 channels
        u2 = torch.cat([u2, d2], dim=1)      # 128 + 128 = 256 channels
        u2 = self.up_block2(u2, t_emb)       # -> 128 channels
        
        u3 = self.up3(u2)                    # 64 channels
        u3 = torch.cat([u3, d1], dim=1)      # 64 + 64 = 128 channels
        u3 = self.up_block3(u3, t_emb)       # -> 64 channels
        
        # Output
        out = self.out(u3)                   # -> 3 channels
        
        return out

# =====================================================
# MODEL FACTORY FUNCTION
# =====================================================

def get_model(model_name, **kwargs):
    """
    Factory function to get the appropriate model
    
    Args:
        model_name: one of 'FCNN', 'CNN', 'EnhancedCNN', 'VAE', 'GAN', 'Diffusion', 'Energy'
        **kwargs: additional arguments for model initialization
    
    Returns:
        model: initialized PyTorch model
    """
    # TODO: Your existing models from Module 6 (FCNN, CNN, EnhancedCNN, VAE, GAN)
    # Keep your existing code here - don't modify it!
    
    # New models for Assignment 4
    if model_name == 'Diffusion':
        input_channels = kwargs.get('input_channels', 3)
        time_emb_dim = kwargs.get('time_emb_dim', 64)
        return DiffusionUNet(input_channels=input_channels, time_emb_dim=time_emb_dim)
    
    elif model_name == 'Energy':
        input_channels = kwargs.get('input_channels', 3)
        return EnergyModel(input_channels=input_channels)
    
    else:
        raise ValueError(f"Unknown model name: {model_name}")