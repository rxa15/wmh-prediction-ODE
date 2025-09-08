
''' SECTION 1: Call libraries
##
# '''

import os, io, h5py, math, datetime, sys, json

import keras
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, f1_score
from sklearn.metrics import precision_score, recall_score

from src.losses import CategoricalFocalLoss
from src.models import ProbUNet2PriorY1Y2GAN, DiscriminatorSNGAN
from src.models import generator_optimizer, discriminator_optimizer 
from src.models import discriminator_loss, generator_loss

from src.datautils import load_data, data_prep_load_2D, data_prep_save
from src.datautils import convert_to_1hot, convert_from_1hot


print("\n>>> TEST CREATING MODELS AND LOAD WEIGHTS <<<")

# Network parameters
n_chn_gen = 1 # brain T2-FLAIR MRI

# print("n_label  : ", n_label)
# print("n_chn_gen: ", n_chn_gen)
# print("n_chn_dsc: ", n_chn_dsc)

# Input image size
crop = 0
imageSizeOri = 256
imageSize = imageSizeOri - crop

''' SECTION 4: Define classes and functions
## 
# number of labels
# n_label = 5
# 0: background
# 1: shrinking WMH
# 2: growing WMH
# 3: stable WMH
# 4: stroke lesions
# '''
def create_models(imageSize=256, n_chn_gen=1, n_label=5):

    n_chn_dsc = n_chn_gen + n_label + 1

    all_networks = []
    C0 = 0.25  
    C1 = 0.75
    C2 = 0.75
    C3 = 0.50
    C4 = 0.50

    alpha = [[C0, C1, C2, C3, C4]]
    cost_func = CategoricalFocalLoss(alpha=alpha, gamma=2.0)

    discriminator = DiscriminatorSNGAN(
        encoder_filters=(32,64,128,256,512),
        downsample_rates=(2,2,2,2,2),
        filter_sizes=(3,3,3,3,3),
        n_downsamples=5,
        n_convs_per_block=4,
        conv_activation='relu',
        encoder_block_type='stride',
        input_shape=(imageSize, imageSize, n_chn_dsc),
        type='2D'
    )

    # Instantiate the ProbUNet_GAN model
    my_network_1 = ProbUNet2PriorY1Y2GAN(
        discriminator=discriminator,
        num_filters=[64,128,256,512,1024],
        latent_dim=4,
        discriminator_extra_steps=5,
        cost_function=cost_func,
        n_label=n_label,
        resolution_lvl=5,
        img_shape=(imageSize, imageSize, n_chn_gen),
        seg_shape=(imageSize, imageSize, n_label),
        downsample_signal=(2,2,2,2,2)
    )

    # Compile the UNet_GAN3D model
    my_network_1.batch_size = 16
    my_network_1.prior_opt = generator_optimizer
    my_network_1.posterior_opt = generator_optimizer
    my_network_1.d_optimizer = discriminator_optimizer
    my_network_1.g_optimizer = generator_optimizer
    my_network_1.g_loss_fn = generator_loss
    my_network_1.d_loss_fn = nn.BCEWithLogitsLoss()


    # Instantiate the ProbUNet_GAN model
    my_network_2 = ProbUNet2PriorY1Y2GAN(
        discriminator=discriminator,
        num_filters=[64,128,256,512,1024],
        latent_dim=4,
        discriminator_extra_steps=5,
        cost_function=cost_func,
        n_label=n_label,
        resolution_lvl=5,
        img_shape=(imageSize, imageSize, n_chn_gen),
        seg_shape=(imageSize, imageSize, n_label),
        downsample_signal=(2,2,2,2,2)
    )

    # Compile the UNet_GAN3D model
    my_network_2.batch_size = 16
    my_network_2.prior_opt = generator_optimizer
    my_network_2.posterior_opt = generator_optimizer
    my_network_2.d_optimizer = discriminator_optimizer
    my_network_2.g_optimizer = generator_optimizer
    my_network_2.g_loss_fn = generator_loss
    my_network_2.d_loss_fn = nn.BCEWithLogitsLoss()

    # Instantiate the ProbUNet_GAN model
    my_network_3 = ProbUNet2PriorY1Y2GAN(
        discriminator=discriminator,
        num_filters=[64,128,256,512,1024],
        latent_dim=4,
        discriminator_extra_steps=5,
        cost_function=cost_func,
        n_label=n_label,
        resolution_lvl=5,
        img_shape=(imageSize, imageSize, n_chn_gen),
        seg_shape=(imageSize, imageSize, n_label),
        downsample_signal=(2,2,2,2,2)
    )

    # Compile the UNet_GAN3D model
    my_network_3.batch_size = 16
    my_network_3.prior_opt = generator_optimizer
    my_network_3.posterior_opt = generator_optimizer
    my_network_3.d_optimizer = discriminator_optimizer
    my_network_3.g_optimizer = generator_optimizer
    my_network_3.g_loss_fn = generator_loss
    my_network_3.d_loss_fn = nn.BCEWithLogitsLoss()

    # Instantiate the ProbUNet_GAN model
    my_network_4 = ProbUNet2PriorY1Y2GAN(
        discriminator=discriminator,
        num_filters=[64,128,256,512,1024],
        latent_dim=4,
        discriminator_extra_steps=5,
        cost_function=cost_func,
        n_label=n_label,
        resolution_lvl=5,
        img_shape=(imageSize, imageSize, n_chn_gen),
        seg_shape=(imageSize, imageSize, n_label),
        downsample_signal=(2,2,2,2,2)
    )

    # Compile the UNet_GAN3D model
    my_network_4.batch_size = 16
    my_network_4.prior_opt = generator_optimizer    
    my_network_4.posterior_opt = generator_optimizer
    my_network_4.d_optimizer = discriminator_optimizer
    my_network_4.g_optimizer = generator_optimizer
    my_network_4.g_loss_fn = generator_loss
    my_network_4.d_loss_fn = nn.BCEWithLogitsLoss()

    all_networks.append(my_network_1)
    all_networks.append(my_network_2)
    all_networks.append(my_network_3)
    all_networks.append(my_network_4)

    all_networks[0].built = True
    all_networks[1].built = True
    all_networks[2].built = True
    all_networks[3].built = True

    return all_networks