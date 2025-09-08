import torch 
import torch.nn as nn
import torch.nn.functional as F

from src.utils import to_tuple
from typing import Tuple, Optional, Union

# def handle_block_names(stage, cols, type_block='decoder', type_act='relu'):
#     conv_name = '{}_stage{}-{}_conv'.format(type_block, stage, cols)
#     bn_name = '{}_stage{}-{}_bn'.format(type_block, stage, cols)
#     act_name = '{}_stage{}-{}_{}'.format(type_block, stage, cols, type_act)
#     return conv_name, bn_name, act_name


# def handle_att_names(stage, cols, type_block='decoder', type_act='relu'):
#     conv_name = '{}_stage{}-{}_conv'.format(type_block, stage, cols)
#     bn_name = '{}_stage{}-{}_bn'.format(type_block, stage, cols)
#     act_name = '{}_stage{}-{}_relu'.format(type_block, stage, cols)
#     up_name = '{}_stage{}-{}_upat'.format(type_block, stage, cols)
#     add_name = '{}_stage{}-{}_add'.format(type_block, stage, cols)
#     sigmoid_name = '{}_stage{}-{}_sigmoid'.format(type_block, stage, cols)
#     mul_name = '{}_stage{}-{}_mul'.format(type_block, stage, cols)
#     merge_name = 'merge_{}-{}'.format(stage, cols)

#     return conv_name, bn_name, act_name, up_name, merge_name, add_name, sigmoid_name, mul_name


class ConvReLU(nn.Module):
    """A simple Conv + ReLU block (or identity activation)."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Union[int, tuple] = 3,
                 use_batchnorm: bool = True, activation: str = 'relu'):
        super().__init__()
        self.use_batchnorm = use_batchnorm
        self.activation_fn = getattr(F, activation) if activation != 'identity' else None
        
        kernel_size = to_tuple(kernel_size)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding="same")

        if use_batchnorm:
            self.bn = nn.BatchNorm2d(out_channels)

        # Initialize weights
        nn.init.kaiming_normal_(self.conv.weight)
        if use_batchnorm:
            nn.init.constant_(self.bn.weight, 1)
            nn.init.constant_(self.bn.bias, 0)

    def forward(self, x):
        x = self.conv(x)
        if self.use_batchnorm:
            x = self.bn(x)
        if self.activation_fn:
            x = self.activation_fn(x)
        return x

class ConvBlock(nn.Module):
    """A sequence of ConvReLU blocks."""
    def __init__(self, in_channels: int, out_channels: int, stage: int, cols: int,
                 kernel_size: Union[int, tuple] = 3, use_batchnorm: bool = True,
                 amount: int = 3, activation: str = 'relu', type_block: str = 'encoder'):
        super().__init__()
        self.amount = amount
        self.activation_fn = getattr(F, activation) if activation != 'identity' else None

        # Build sequential layers
        layers = []
        for i in range(amount):
            conv_in = in_channels if i == 0 else out_channels
            conv_out = out_channels
            layer = ConvReLU(
                in_channels=conv_in,
                out_channels=conv_out,
                kernel_size=kernel_size,
                use_batchnorm=use_batchnorm,
                activation=activation
            )
            layers.append(layer)
        
        self.convs = nn.Sequential(*layers)

    def forward(self, x):
        return self.convs(x)

class AttentionBlock(nn.Module):
    """Attention mechanism using skip connection and sigmoid gating."""
    def __init__(self, filters: int, skip: torch.Tensor, stage: int, cols: int,
                 upsample_rate: tuple = (2, 2)):
        super().__init__()
        self.filters = filters
        self.skip = skip
        self.upsample_rate = to_tuple(upsample_rate)

        # Upsample input
        self.up_conv = ConvReLU(filters, filters, kernel_size=3, use_batchnorm=True, activation='relu')

        # Transform skip and up paths
        self.conv_skip = nn.Conv2d(skip.size(1), filters, kernel_size=1, padding="same")
        self.conv_up = nn.Conv2d(filters, filters, kernel_size=1, padding="same")

        # Attention map
        self.attention_conv = nn.Conv2d(filters, 1, kernel_size=1, padding="same")
        self.sigmoid = nn.Sigmoid()

        # Initialize weights
        nn.init.kaiming_normal_(self.conv_skip.weight)
        nn.init.kaiming_normal_(self.conv_up.weight)
        nn.init.kaiming_normal_(self.attention_conv.weight)

    def forward(self, x):
        # Upsample input
        x_up = self.up_conv(x)

        # Transform skip and up features
        x1 = self.conv_skip(self.skip)
        x2 = self.conv_up(x_up)

        # Add features
        x = x1 + x2
        x = F.relu(x)

        # Compute attention map
        x = self.attention_conv(x)
        x = self.sigmoid(x)

        # Apply attention to skip
        x = self.skip * x
        return x

class ConcatenationBlock(nn.Module):
    """Concatenate skip connection after upsampling and two convs."""
    def __init__(self, filters: int, skip: torch.Tensor, stage: int, cols: int,
                 upsample_rate: tuple = (2, 2)):
        super().__init__()
        self.skip = skip
        self.upsample_rate = to_tuple(upsample_rate)

        # Up-sampling + convolutions
        self.up_conv1 = ConvReLU(filters, filters, kernel_size=3, use_batchnorm=True, activation='relu')
        self.up_conv2 = ConvReLU(filters, filters, kernel_size=3, use_batchnorm=True, activation='relu')

    def forward(self, x):
        # Upsample and apply convs
        x = F.interpolate(x, scale_factor=self.upsample_rate, mode='bilinear', align_corners=False)
        x = self.up_conv1(x)
        x = self.up_conv2(x)

        # Concatenate with skip
        x = torch.cat([self.skip, x], dim=1)
        return x

class ZMuSigma(nn.Module):
    """Generate latent variable z from mu and sigma (VAE style)."""
    def __init__(self, filters: int, stage: int, cols: int, use_batchnorm: bool = True):
        super().__init__()
        self.filters = filters
        self.stage = stage
        self.cols = cols

        # Mu branch (identity activation)
        self.mu_conv = ConvBlock(
            in_channels=filters, out_channels=filters,
            stage=stage, cols=cols, amount=1, kernel_size=1,
            use_batchnorm=use_batchnorm, activation='identity'
        )

        # Sigma branch (softplus to ensure positivity)
        self.sigma_conv = ConvBlock(
            in_channels=filters, out_channels=filters,
            stage=stage, cols=cols, amount=1, kernel_size=1,
            use_batchnorm=use_batchnorm, activation='softplus'
        )

    def forward(self, x):
        mu = self.mu_conv(x)
        sigma = self.sigma_conv(x)

        # Sample epsilon
        eps = torch.randn_like(mu)  # Standard normal noise

        # z = mu + sigma * epsilon
        z = mu + sigma * eps

        return z, mu, sigma

class IncreaseResolution(nn.Module):
    """Upsample multiple times with conv blocks."""
    def __init__(self, filters: int, stage: int, cols: int, times: int):
        super().__init__()
        self.times = times

        # Store upsampling and convolution blocks
        self.blocks = nn.ModuleList()
        for _ in range(times):
            up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            conv = ConvBlock(
                in_channels=filters, out_channels=filters,
                stage=stage, cols=cols, amount=1, kernel_size=3,
                use_batchnorm=True, activation='relu', type_block='z_post'
            )
            self.blocks.append(nn.Sequential(up, conv))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x