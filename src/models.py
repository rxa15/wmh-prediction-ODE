import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Optional

from src.blocks import (
    Conv2DBlock, Conv3DBlock, Upsample2D_block, DownBlock2D, 
    SpectralNormalizationConv2D, SpectralNormalizationConv3D,
    AttentionBlock2D
)
from src.helpers import ConvReLU, ConvBlock, ZMuSigma, ConcatenationBlock
import src.losses as loss

# Instantiate the optimizer for both networks
# (learning_rate=0.0002, beta_1=0.5 are recommended)
generator_optimizer = torch.optim.Adam(
    learning_rate=0.0002, beta_1=0.5, beta_2=0.9
)
discriminator_optimizer = torch.optim.Adam(
    learning_rate=0.0002, beta_1=0.5, beta_2=0.9
)

class ProbUNet2PriorY1Y2GAN(nn.Module):
    def __init__(
        self,
        discriminator,
        num_filters,
        latent_dim,
        discriminator_extra_steps=3,
        cost_function=None,
        n_label=1,
        resolution_lvl=5,
        img_shape=(1, None, None),  # PyTorch format: (C, H, W)
        seg_shape=(1, None, None),
        downsample_signal=(2, 2, 2, 2, 2)
    ):
        super().__init__()
        
        # Probability UNet parameters
        self.num_filters = num_filters
        self.resolution_lvl = resolution_lvl
        self.downsample_signal = downsample_signal
        self.n_label = n_label
        self.latent_dim = latent_dim
        
        # Build networks
        self.generator = self._build_unet(img_shape, latent_dim)
        self.prior = self._build_latent_space_net(img_shape, None, latent_dim, name='prior')
        self.posterior = self._build_latent_space_net(img_shape, seg_shape, latent_dim, name='posterior')
        
        # GAN parameters
        self.d_steps = discriminator_extra_steps
        self.focal_val_loss = cost_function
        self.discriminator = discriminator
        
        # Loss tracking
        self.d_loss_history = []
        self.g_loss_history = []
        self.fcl_loss_history = []

    def _build_latent_space_net(self, img_shape, seg_shape=None, latent_dim=32, name='latent_net'):
        """Build prior or posterior network"""
        if seg_shape is not None:
            # Posterior: concatenate image and segmentation
            in_channels = img_shape[0] + seg_shape[0]
        else:
            # Prior: only image
            in_channels = img_shape[0]
        
        layers = []
        current_channels = in_channels
        
        # Encoder blocks
        for i in range(self.resolution_lvl):
            if i == 0:
                layers.append(ConvBlock(
                    in_channels=current_channels,
                    out_channels=self.num_filters[i],
                    stage=0, cols=i,
                    amount=2,
                    activation='relu',
                    use_batchnorm=True,
                    type_block='encoder_latent'
                ))
            else:
                layers.append(nn.MaxPool2d(kernel_size=self.downsample_signal[i]))
                layers.append(ConvBlock(
                    in_channels=self.num_filters[i-1],
                    out_channels=self.num_filters[i],
                    stage=0, cols=i,
                    amount=2,
                    activation='relu',
                    use_batchnorm=True,
                    type_block='encoder_latent'
                ))
            current_channels = self.num_filters[i]
        
        # Z sampling layer
        z_layer = ZMuSigma(
            filters=current_channels,
            stage=0,
            cols=self.resolution_lvl + 1,
            use_batchnorm=True
        )
        
        return LatentSpaceNet(nn.Sequential(*layers), z_layer, seg_shape is not None)

    def _build_unet(self, img_shape, latent_dim):
        """Build U-Net generator"""
        return UNetGenerator(
            img_shape=img_shape,
            latent_dim=latent_dim,
            num_filters=self.num_filters,
            resolution_lvl=self.resolution_lvl,
            downsample_signal=self.downsample_signal,
            n_label=self.n_label
        )

    def forward(self, real_images):
        """Forward pass for inference"""
        if isinstance(real_images, (list, tuple)) and len(real_images) > 1:
            real_brain_mri_y1 = real_images[0]
            real_brain_mri_y2 = real_images[1]
        else:
            real_brain_mri_y1 = real_images
        
        z_prior, mu_prior, sigma_prior = self.prior(real_brain_mri_y1)
        pred_dem = self.generator(real_brain_mri_y1, z_prior)
        return pred_dem

    def predict(self, real_images, batch_size=32):
        """Batch prediction"""
        self.eval()
        with torch.no_grad():
            if isinstance(real_images, (tuple, list)) and len(real_images) > 1:
                real_brain_mri_y1 = real_images[0]
                real_brain_mri_y2 = real_images[1]
            else:
                real_brain_mri_y1 = real_images

            n = real_brain_mri_y1.shape[0]
            num_iter = int(np.ceil(n / batch_size))
            pred_dem = []
            
            for i in range(num_iter):
                batch_imgs = real_brain_mri_y1[i * batch_size:(i + 1) * batch_size]
                z_prior, _, _ = self.prior(batch_imgs)
                temp_result = self.generator(batch_imgs, z_prior)
                pred_dem.append(temp_result)
            
            return torch.cat(pred_dem, dim=0)

    def kl_divergence(self, mu0, sigma0, mu1, sigma1):
        """Compute KL divergence between two Gaussian distributions"""
        sigma0_sq = sigma0.pow(2).flatten()
        sigma1_sq = sigma1.pow(2).flatten()
        mu0_flat = mu0.flatten()
        mu1_flat = mu1.flatten()
        
        log_sigma0 = torch.log(sigma0_sq + 1e-10)
        log_sigma1 = torch.log(sigma1_sq + 1e-10)
        
        kl = 0.5 * torch.sum(
            (sigma0_sq + (mu1_flat - mu0_flat).pow(2)) / (sigma1_sq + 1e-10) +
            log_sigma1 - log_sigma0 - 1
        )
        return kl.mean()

    def training_step(self, batch, optimizers):
        """Single training step"""
        prior_opt, posterior_opt, d_optimizer, g_optimizer = optimizers
        
        if isinstance(batch, (list, tuple)):
            real_brain_mri = batch[0]
            real_dem = batch[1]
        
        if len(real_brain_mri) > 1:
            real_brain_mri_y1 = real_brain_mri[0]
            real_brain_mri_y2 = real_brain_mri[1]
        
        batch_size = real_brain_mri_y1.shape[0]
        
        # Train Prior and Posterior
        prior_opt.zero_grad()
        posterior_opt.zero_grad()
        
        _, mu_prior, sigma_prior = self.prior(real_brain_mri_y1)
        _, mu_posterior, sigma_posterior = self.posterior(real_brain_mri_y2, real_dem)
        kl_loss = self.kl_divergence(mu_posterior, sigma_posterior, mu_prior, sigma_prior)
        
        kl_loss.backward()
        prior_opt.step()
        posterior_opt.step()
        
        # Train Discriminator
        for i in range(self.d_steps):
            d_optimizer.zero_grad()
            
            # Generate fake images
            z_posterior, _, _ = self.posterior(real_brain_mri_y2, real_dem)
            pred_dem = self.generator(real_brain_mri_y1, z_posterior)
            
            # Create pairs
            fake_pairs = torch.cat([real_brain_mri_y1, real_brain_mri_y2, pred_dem], dim=1)
            real_pairs = torch.cat([real_brain_mri_y1, real_brain_mri_y2, real_dem], dim=1)
            
            # Combine images and create labels
            combined_images = torch.cat([fake_pairs, real_pairs], dim=0)
            labels = torch.cat([
                torch.ones((batch_size, 1), device=combined_images.device),
                torch.zeros((batch_size, 1), device=combined_images.device)
            ], dim=0)
            
            # Add noise to labels
            labels += 0.05 * torch.rand_like(labels)
            
            # Discriminator forward
            predictions = self.discriminator(combined_images)
            d_loss = F.binary_cross_entropy_with_logits(predictions, labels)
            
            d_loss.backward()
            d_optimizer.step()
        
        # Train Generator
        g_optimizer.zero_grad()
        
        misleading_labels = torch.zeros((batch_size, 1), device=real_brain_mri_y1.device)
        
        z_posterior, _, _ = self.posterior(real_brain_mri_y2, real_dem)
        pred_dem = self.generator(real_brain_mri_y1, z_posterior)
        
        # Focal loss
        fcl_loss = self.focal_val_loss(real_dem, pred_dem).mean()
        
        # GAN loss
        fake_pairs = torch.cat([real_brain_mri_y1, real_brain_mri_y2, pred_dem], dim=1)
        gen_img_logits = self.discriminator(fake_pairs)
        g_loss = F.binary_cross_entropy_with_logits(gen_img_logits, misleading_labels) + fcl_loss
        
        g_loss.backward()
        g_optimizer.step()
        
        return {
            "d_loss": d_loss.item(),
            "g_loss": g_loss.item(),
            "fcl_loss": fcl_loss.item(),
            "kl_loss": kl_loss.item()
        }


class LatentSpaceNet(nn.Module):
    """Wrapper for latent space networks (prior/posterior)"""
    def __init__(self, encoder, z_layer, is_posterior=False):
        super().__init__()
        self.encoder = encoder
        self.z_layer = z_layer
        self.is_posterior = is_posterior

    def forward(self, x, seg=None):
        if self.is_posterior and seg is not None:
            x = torch.cat([x, seg], dim=1)
        
        features = self.encoder(x)
        z, mu, sigma = self.z_layer(features)
        return z, mu, sigma


class UNetGenerator(nn.Module):
    """U-Net Generator for Probabilistic U-Net"""
    def __init__(self, img_shape, latent_dim, num_filters, resolution_lvl, downsample_signal, n_label):
        super().__init__()
        self.img_shape = img_shape
        self.latent_dim = latent_dim
        self.num_filters = num_filters
        self.resolution_lvl = resolution_lvl
        self.downsample_signal = downsample_signal
        self.n_label = n_label
        
        # Encoder
        self.encoder_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        
        in_channels = img_shape[0]
        for i in range(resolution_lvl):
            block = ConvBlock(
                in_channels=in_channels if i == 0 else num_filters[i-1],
                out_channels=num_filters[i],
                stage=0, cols=i,
                amount=2,
                activation='relu',
                use_batchnorm=True,
                type_block='encoder'
            )
            self.encoder_blocks.append(block)
            
            if i < resolution_lvl - 1:
                self.pools.append(nn.MaxPool2d(kernel_size=downsample_signal[i]))
        
        # Decoder
        self.decoder_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        
        for i in reversed(range(resolution_lvl - 1)):
            self.upsamples.append(nn.Upsample(scale_factor=downsample_signal[i], mode='bilinear', align_corners=False))
            
            # Calculate input channels for decoder block
            decoder_in_channels = num_filters[i+1] + num_filters[i]  # upsampled + skip
            
            block = ConvBlock(
                in_channels=decoder_in_channels,
                out_channels=num_filters[i],
                stage=0, cols=i,
                amount=2,
                activation='relu',
                use_batchnorm=True,
                type_block='decoder'
            )
            self.decoder_blocks.append(block)
        
        # Final layers
        final_in_channels = num_filters[0] + latent_dim
        self.final_conv1 = ConvBlock(
            in_channels=final_in_channels,
            out_channels=num_filters[0],
            stage=0, cols=0,
            amount=2,
            activation='relu',
            use_batchnorm=True,
            type_block='final'
        )
        
        # Output layer
        if n_label == 1:
            self.output_conv = nn.Sequential(
                nn.Conv2d(num_filters[0], 1, kernel_size=1, padding=0),
                nn.Sigmoid()
            )
        else:
            self.output_conv = nn.Sequential(
                nn.Conv2d(num_filters[0], n_label, kernel_size=1, padding=0),
                nn.Softmax(dim=1)
            )

    def forward(self, x, z_sample):
        # Encoder with DownBlock2D
        skip_connections = []
        
        for i, (encoder_block, pool) in enumerate(zip(self.encoder_blocks, self.pools + [None])):
            x = encoder_block(x)
            skip_connections.append(x)
            if pool is not None:
                x = pool(x)
        
        skip_connections = skip_connections[:-1]  # Remove bottleneck
        
        # Decoder with Upsample2D_block
        for i, decoder_block in enumerate(self.decoder_blocks):
            skip_idx = len(skip_connections) - 1 - i
            skip_connection = skip_connections[skip_idx]
            # Upsample2D_block handles upsampling and skip connection internally
            x = decoder_block(x, skip=skip_connection)
        
        # Broadcast z_sample to match spatial dimensions
        batch_size, _, h, w = x.shape
        z_broadcast = z_sample.expand(batch_size, self.latent_dim, h, w)
        
        # Final concatenation and output
        x = torch.cat([x, z_broadcast], dim=1)
        x = self.final_conv1(x)
        x = self.output_conv(x)
        
        return x


class DiscriminatorSNGAN(nn.Module):
    """Spectral Normalized GAN Discriminator"""
    def __init__(
        self,
        encoder_filters=(32, 64, 128, 256, 512),
        downsample_rates=(2, 2, 2, 2, 2),
        filter_sizes=(5, 5, 3, 3, 3),
        n_downsamples=5,
        n_convs_per_block=2,
        conv_activation='relu',
        encoder_block_type='downsampling',
        input_shape=(3, None, None)  # PyTorch format: (C, H, W)
    ):
        super().__init__()
        
        self.encoder_filters = encoder_filters
        self.downsample_rates = downsample_rates
        self.filter_sizes = filter_sizes
        self.n_downsamples = n_downsamples
        self.n_convs_per_block = n_convs_per_block
        self.conv_activation = conv_activation
        self.encoder_block_type = encoder_block_type
        
        # Build encoder blocks
        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        
        in_channels = input_shape[0]
        
        for i in range(n_downsamples):
            if i == 0:
                block = SpectralNormalizationConv2D(
                    in_channels=in_channels,
                    out_channels=encoder_filters[i],
                    kernel_size=filter_sizes[i],
                    n_convs_per_block=n_convs_per_block,
                    activation=conv_activation
                )
            else:
                if encoder_block_type == 'downsampling':
                    self.pools.append(nn.MaxPool2d(kernel_size=downsample_rates[i]))
                elif encoder_block_type == 'stride':
                    stride_conv = nn.utils.spectral_norm(
                        nn.Conv2d(
                            encoder_filters[i-1],
                            encoder_filters[i],
                            kernel_size=downsample_rates[i],
                            stride=downsample_rates[i],
                            padding='same'
                        )
                    )
                    self.pools.append(stride_conv)
                
                block = SpectralNormalizationConv2D(
                    in_channels=encoder_filters[i-1] if encoder_block_type == 'downsampling' else encoder_filters[i],
                    out_channels=encoder_filters[i],
                    kernel_size=filter_sizes[i],
                    n_convs_per_block=n_convs_per_block,
                    activation=conv_activation
                )
            
            self.blocks.append(block)
            in_channels = encoder_filters[i]
        
        # Final layers
        self.final_conv = nn.utils.spectral_norm(
            nn.Conv2d(encoder_filters[-1], 1, kernel_size=1, padding=0)
        )
        self.flatten = nn.Flatten()
        self.final_dense = nn.Linear(1, 1)  # Will be adjusted based on input size
        
        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        pool_idx = 0
        
        for i, block in enumerate(self.blocks):
            if i == 0:
                x = block(x)
            else:
                if self.encoder_block_type == 'downsampling':
                    x = self.pools[pool_idx](x)
                elif self.encoder_block_type == 'stride':
                    x = self.pools[pool_idx](x)
                    x = F.relu(x)  # Apply activation after stride conv
                pool_idx += 1
                x = block(x)
        
        x = self.final_conv(x)
        x = F.relu(x)
        x = self.flatten(x)
        
        # Dynamically adjust final dense layer
        if not hasattr(self, '_final_dense_adjusted'):
            self.final_dense = nn.Linear(x.shape[1], 1)
            self._final_dense_adjusted = True
            
        x = self.final_dense(x)
        return x


# Loss functions
def generator_loss(misleading_labels, fake_logits, fake_imgs, real_imgs, loss_weights=[0.25, 0.75, 0.75, 0.5]):
    """Generator loss combining adversarial and focal loss"""
    bce = F.binary_cross_entropy_with_logits(fake_logits, misleading_labels)
    
    # Extract DEM channels (assuming first channel is brain MRI, rest is DEM)
    real_dem = real_imgs[:, 1:, :, :]
    fake_dem = fake_imgs[:, 1:, :, :]
    
    # Focal loss (you'll need to implement this in your losses module)
    # fcl = focal_loss(real_dem, fake_dem, loss_weights)
    
    return bce  # + fcl (add focal loss when implemented)


def discriminator_loss(real_logits, fake_logits):
    """Discriminator loss (Wasserstein-style)"""
    real_loss = torch.mean(real_logits)
    fake_loss = torch.mean(fake_logits)
    return fake_loss - real_loss


# Factory function for easy model creation
def create_prob_unet_gan(
    latent_dim=32,
    num_filters=(32, 64, 128, 256, 512),
    n_label=1,
    resolution_lvl=5,
    img_shape=(1, 256, 256),
    seg_shape=(1, 256, 256),
    discriminator_params=None
):
    """Factory function to create ProbUNet2PriorY1Y2GAN model"""
    
    if discriminator_params is None:
        discriminator_params = {
            'input_shape': (3, 256, 256),  # brain_y1 + brain_y2 + dem
            'encoder_filters': (32, 64, 128, 256, 512),
            'downsample_rates': (2, 2, 2, 2, 2),
            'filter_sizes': (5, 5, 3, 3, 3),
            'n_downsamples': 5,
            'n_convs_per_block': 2,
            'conv_activation': 'relu',
            'encoder_block_type': 'downsampling'
        }
    
    discriminator = DiscriminatorSNGAN(**discriminator_params)
    
    model = ProbUNet2PriorY1Y2GAN(
        discriminator=discriminator,
        num_filters=num_filters,
        latent_dim=latent_dim,
        n_label=n_label,
        resolution_lvl=resolution_lvl,
        img_shape=img_shape,
        seg_shape=seg_shape
    )
    
    return model