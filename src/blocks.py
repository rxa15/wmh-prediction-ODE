import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from src.utils import to_tuple
from typing import Optional, Union, List

# def handle_block_names(stage: int, cols: int, type_: str = 'decoder'):
#     temp = 'upsample' if type_ == 'decoder' else 'downsample'
#     conv_name = f'{type_}_stage{stage}-{cols}_conv'
#     bn_name = f'{type_}_stage{stage}-{cols}_bn'
#     up_name = f'{type_}_stage{stage}-{cols}_{temp}'
#     merge_name = f'merge_{stage}-{cols}'
#     return conv_name, bn_name, up_name, merge_name

# def handle_operation_names(stage: int, cols: int, type_: str = 'decoder', type_operation: str = 'add'):
#     return f'{type_}_stage{stage}-{cols}_{type_operation}'

# def handle_activation_names(stage: int, cols: int, type_: str = 'decoder', type_activation: str = 'relu'):
#     return f'{type_}_stage{stage}-{cols}_act_{type_activation}'


class Conv2DBlock(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 activation='relu',
                 use_batchnorm=False):
        super().__init__()
        layers = []
        layers.append(
            nn.Conv2d(in_channels,
                      out_channels,
                      kernel_size,
                      stride=stride,
                      padding=padding,
                      bias=not use_batchnorm))
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        if activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'sigmoid':
            layers.append(nn.Sigmoid())
        # … add other activations as needed
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv(x)
        if self.use_batchnorm:
            x = self.bn(x)
        if self.activation_fn:
            x = self.activation_fn(x)
        return x

class Conv3DBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: 3,
                 strides: 1, activation: str = 'relu', use_batchnorm: bool = False):
        super().__init__()
        self.use_batchnorm = use_batchnorm
        self.activation_fn = getattr(F, activation) if activation else None
        
        kernel_size = to_tuple(kernel_size, n=3)
        strides = to_tuple(strides, n=3)

        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=strides, padding="same")
        
        if use_batchnorm:
            self.bn = nn.BatchNorm3d(out_channels)
        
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

class Upsample2D_block(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 stage,
                 cols,
                 upsample_rate=(2, 2),
                 n_convs_per_block=2,
                 kernel_size=3,
                 activation='relu',
                 use_batchnorm=False,
                 dropout=0,
                 skip: Optional[Union[torch.Tensor, List]] = None):
        
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=upsample_rate,
                                    mode='bilinear',
                                    align_corners=True)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
        self.n_convs = n_convs_per_block
        self.skip = skip

        # after upsampling (and concatenation) the channel count is variable,
        # so you’ll pass it in forward().  Here we store conv‐blocks in a ModuleList:
        self.convs = nn.ModuleList()
        for i in range(n_convs_per_block):
            # (in_channels will be re‐computed in forward)
            self.convs.append(
                Conv2DBlock(
                    in_channels=None,  # placeholder
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    activation=activation,
                    use_batchnorm=use_batchnorm))

    def forward(self, x, skip=None):
        x = self.upsample(x)
        if skip is not None:
            if isinstance(skip, list):
                x = torch.cat([x, *skip], dim=1)
            else:
                x = torch.cat([x, skip], dim=1)
        if self.dropout:
            x = self.dropout(x)

        # Now we know x.shape[1], so we can instantiate the convs on first pass.
        # (Or you can do a small hack: if conv.in_channels is None, replace it now.)
        for conv in self.convs:
            if conv.block[0].in_channels is None:
                conv.block[0] = nn.Conv2d(x.shape[1],
                                          conv.block[0].out_channels,
                                          conv.block[0].kernel_size,
                                          padding=conv.block[0].padding,
                                          bias=conv.block[0].bias is not None)
                if len(conv.block) > 1 and isinstance(conv.block[1], nn.BatchNorm2d):
                    conv.block[1] = nn.BatchNorm2d(conv.block[0].out_channels)
            x = conv(x)
        return x

class DownBlock2D(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 n_convs_per_block=2,
                 kernel_size=3,
                 activation='relu',
                 use_batchnorm=False,
                 dropout=0):
        super().__init__()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
        layers = []
        for i in range(n_convs_per_block):
            layers.append(
                Conv2DBlock(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    activation=activation,
                    use_batchnorm=use_batchnorm))
        self.conv_block = nn.Sequential(*layers)

    def forward(self, x, skip=None):
        if skip is not None:
            if isinstance(skip, list):
                x = torch.cat([x, *skip], dim=1)
            else:
                x = torch.cat([x, skip], dim=1)
        if self.dropout:
            x = self.dropout(x)
        return self.conv_block(x)
    
class DownBlock3D(nn.Module):
    """3D Downsampling block."""
    def __init__(self, in_channels: int, out_channels: int, stage: int, cols: int,
                 kernel_size: Union[int, tuple] = 3, n_convs_per_block: int = 2,
                 activation: str = 'relu', use_batchnorm: bool = False):
        super().__init__()

        self.convs = nn.Sequential()
        for i in range(n_convs_per_block):
            conv_block = Conv3DBlock(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                activation=activation,
                use_batchnorm=use_batchnorm,
            )
            self.convs.add_module(f"conv_{i+1}", conv_block)

    def forward(self, x):
        x = self.convs(x)
        return x

class SNConv2D(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 use_bias=True,
                 n_convs=1,
                 activation='relu'):
        super().__init__()
        layers = []
        for i in range(n_convs):
            conv = nn.Conv2d(in_channels if i == 0 else out_channels,
                             out_channels,
                             kernel_size,
                             stride=stride,
                             padding=padding,
                             bias=use_bias)
            layers.append(spectral_norm(conv))
            if activation == 'relu':
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class AttentionBlock2D(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        # F_g: channels of gating signal (up‐sampled)
        # F_l: channels of skip connection
        # F_int: intermediate channels
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """
        g: gating signal: upsampled feature
        x: skip‐connection feature
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class Upsample3DBlock(nn.Module):
    """Upsampling using trilinear interpolation + convolutions."""
    def __init__(self, in_channels: int, out_channels: int, stage: int, cols: int,
                 kernel_size: Union[int, tuple] = 3, upsample_rate: Union[int, tuple] = 2,
                 dropout: float = 0., n_convs_per_block: int = 2, activation: str = 'relu',
                 use_batchnorm: bool = False, skip: Optional[Union[torch.Tensor, List]] = None):
        super().__init__()
        self.upsample_rate = to_tuple(upsample_rate)
        self.dropout_rate = dropout
        self.n_convs = n_convs_per_block
        self.skip = skip

        # Up-sampling layer
        self.up = nn.Upsample(scale_factor=upsample_rate, mode='trilinear', align_corners=False)

        # Dropout
        if dropout > 0:
            self.dropout = nn.Dropout3d(dropout)
        else:
            self.dropout = nn.Identity()

        # Convolutional blocks
        self.convs = nn.Sequential()
        for i in range(n_convs_per_block):
            conv_block = Conv3DBlock(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                activation=activation,
                use_batchnorm=use_batchnorm,
            )
            self.convs.add_module(f"conv_{i+1}", conv_block)

    def forward(self, x):
        # Upsample
        x = self.up(x)

        # Skip connection handling
        if self.skip is not None:
            if isinstance(self.skip, list):
                skips = [s for s in self.skip if s is not None]
                if len(skips) > 0:
                    x = torch.cat([x] + skips, dim=1)
            elif self.skip is not None:
                x = torch.cat([x, self.skip], dim=1)

        # Dropout
        x = self.dropout(x)

        # Apply convolutions
        x = self.convs(x)
        return x

class Transpose2DBlock(nn.Module):
    """Upsampling block using transposed convolution."""
    def __init__(self, in_channels: int, out_channels: int, stage: int, cols: int,
                 kernel_size: Union[int, tuple] = 3, n_convs_per_block: int = 2,
                 upsample_rate: Union[int, tuple] = 2, dropout: float = 0.,
                 transpose_kernel_size: Union[int, tuple] = 4, activation: str = 'relu',
                 use_batchnorm: bool = False, skip: Optional[Union[torch.Tensor, List]] = None):
        super().__init__()
        self.upsample_rate = to_tuple(upsample_rate)
        self.transpose_kernel_size = to_tuple(transpose_kernel_size)
        self.dropout_rate = dropout
        self.n_convs = n_convs_per_block
        self.skip = skip

        # Up-sampling via Transposed Conv
        self.trans_conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=transpose_kernel_size,
            stride=upsample_rate, padding="same"
        )

        # BatchNorm after transposed conv
        if use_batchnorm:
            self.bn = nn.BatchNorm2d(out_channels)
        else:
            self.bn = nn.Identity()

        # Activation
        self.activation_fn = getattr(F, activation)

        # Dropout
        if dropout > 0:
            self.dropout = nn.Dropout2d(dropout)
        else:
            self.dropout = nn.Identity()

        # Convolutions
        self.convs = nn.Sequential()
        for i in range(n_convs_per_block):
            conv_block = Conv2DBlock(
                in_channels=out_channels if i == 0 else out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                activation=activation,
                use_batchnorm=use_batchnorm,
            )
            self.convs.add_module(f"conv_{i+1}", conv_block)

    def forward(self, x):
        # Transposed convolution
        x = self.trans_conv(x)
        x = self.bn(x)
        x = self.activation_fn(x)

        # Skip connection
        if self.skip is not None:
            if isinstance(self.skip, list):
                skips = [s for s in self.skip if s is not None]
                if len(skips) > 0:
                    x = torch.cat([x] + skips, dim=1)
            elif self.skip is not None:
                x = torch.cat([x, self.skip], dim=1)

        # Dropout
        x = self.dropout(x)

        # Apply convolutions
        x = self.convs(x)
        return x

class Transpose3DBlock(nn.Module):
    """Upsampling using transposed convolution."""
    def __init__(self, in_channels: int, out_channels: int, stage: int, cols: int,
                 kernel_size: Union[int, tuple] = 3, n_convs_per_block: int = 2,
                 upsample_rate: Union[int, tuple] = 2, dropout: float = 0.,
                 transpose_kernel_size: Union[int, tuple] = 4, activation: str = 'relu',
                 use_batchnorm: bool = False, skip: Optional[Union[torch.Tensor, List]] = None):
        super().__init__()
        self.upsample_rate = to_tuple(upsample_rate)
        self.transpose_kernel_size = to_tuple(transpose_kernel_size)
        self.dropout_rate = dropout
        self.n_convs = n_convs_per_block
        self.skip = skip

        # Transposed Conv
        self.trans_conv = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=transpose_kernel_size,
            stride=upsample_rate, padding="same"
        )

        # BatchNorm after transposed conv
        if use_batchnorm:
            self.bn = nn.BatchNorm3d(out_channels)
        else:
            self.bn = nn.Identity()

        # Activation
        self.activation_fn = getattr(F, activation)

        # Dropout
        if dropout > 0:
            self.dropout = nn.Dropout3d(dropout)
        else:
            self.dropout = nn.Identity()

        # Convolutions
        self.convs = nn.Sequential()
        for i in range(n_convs_per_block):
            conv_block = Conv3DBlock(
                in_channels=out_channels if i == 0 else out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                activation=activation,
                use_batchnorm=use_batchnorm,
            )
            self.convs.add_module(f"conv_{i+1}", conv_block)

    def forward(self, x):
        # Transposed convolution
        x = self.trans_conv(x)
        x = self.bn(x)
        x = self.activation_fn(x)

        # Skip connection
        if self.skip is not None:
            if isinstance(self.skip, list):
                skips = [s for s in self.skip if s is not None]
                if len(skips) > 0:
                    x = torch.cat([x] + skips, dim=1)
            elif self.skip is not None:
                x = torch.cat([x, self.skip], dim=1)

        # Dropout
        x = self.dropout(x)

        # Apply convolutions
        x = self.convs(x)
        return x

class SpectralNormalizationConv2D(nn.Module):
    """Spectral Normalization applied to Conv2D."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 strides: int = 1, n_convs_per_block: int = 2, activation: str = 'relu'):
        super().__init__()
        self.n_convs = n_convs_per_block
        self.activation_fn = getattr(F, activation)
        
        # We'll apply spectral norm to each conv layer
        self.convs = nn.ModuleList()
        for i in range(n_convs_per_block):
            conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=strides, padding="same")
            # Apply spectral normalization
            conv = nn.utils.spectral_norm(conv)
            self.convs.append(conv)
            
            # Initialize weights
            nn.init.kaiming_normal_(conv.weight)

    def forward(self, x):
        for conv in self.convs:
            x = conv(x)
            x = self.activation_fn(x)
        return x

class SpectralNormalizationConv3D(nn.Module):
    """Spectral Normalization applied to Conv3D."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple = (3,3,3),
                 strides: tuple = (1,1,1), n_convs_per_block: int = 2, activation: str = 'relu'):
        super().__init__()
        self.n_convs = n_convs_per_block
        self.activation_fn = getattr(F, activation)
        
        self.convs = nn.ModuleList()
        for i in range(n_convs_per_block):
            conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=strides, padding="same")
            conv = nn.utils.spectral_norm(conv)
            self.convs.append(conv)
            nn.init.kaiming_normal_(conv.weight)

    def forward(self, x):
        for conv in self.convs:
            x = conv(x)
            x = self.activation_fn(x)
        return x

class UpReluAttention(nn.Module):
    """Simple upsample + conv block for attention mechanism."""
    def __init__(self, filters: int, transpose: bool = False, activation: str = 'relu',
                 use_batchnorm: bool = False):
        super().__init__()
        self.transpose = transpose
        self.activation_fn = getattr(F, activation)
        
        if transpose:
            self.up = nn.ConvTranspose2d(filters, filters, kernel_size=4, stride=2, padding=1)
        else:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
        self.conv_block = Conv2DBlock(
            in_channels=filters, out_channels=filters,
            kernel_size=3, activation=activation, use_batchnorm=use_batchnorm
        )

    def forward(self, x):
        x = self.up(x)
        x = self.conv_block(x)
        return x

class UpRelu3DAttention(nn.Module):
    """3D version of UpReluAttention."""
    def __init__(self, filters: int, transpose: bool = False, activation: str = 'relu',
                 use_batchnorm: bool = False):
        super().__init__()
        self.transpose = transpose
        self.activation_fn = getattr(F, activation)
        
        if transpose:
            self.up = nn.ConvTranspose3d(filters, filters, kernel_size=4, stride=2, padding=1)
        else:
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        
        self.conv_block = Conv3DBlock(
            in_channels=filters, out_channels=filters,
            kernel_size=3, activation=activation, use_batchnorm=use_batchnorm
        )

    def forward(self, x):
        x = self.up(x)
        x = self.conv_block(x)
        return x

class AttentionBlock(nn.Module):
    """CBAM-style attention block."""
    def __init__(self, filters: int, skip: torch.Tensor, stage: int, cols: int,
                 attention_activation: str = 'relu', activation: str = 'relu',
                 upsample_rate: tuple = (2,2)):
        super().__init__()
        self.filters = filters
        self.skip = skip
        self.upsample_rate = to_tuple(upsample_rate)

        # Use upsample block
        self.up_block = UpReluAttention(filters, activation=attention_activation, use_batchnorm=True)

        # Feature transformation
        self.conv_skip = nn.Conv2d(skip.size(1), filters, kernel_size=1, padding="same")
        self.conv_up = nn.Conv2d(filters, filters, kernel_size=1, padding="same")

        # Attention map
        self.attention_conv = nn.Conv2d(filters, 1, kernel_size=1, padding="same")
        self.sigmoid = nn.Sigmoid()

        # Add & Multiply operations
        self.add = torch.add
        self.mul = torch.mul

        # Initialize
        nn.init.kaiming_normal_(self.conv_skip.weight)
        nn.init.kaiming_normal_(self.conv_up.weight)
        nn.init.kaiming_normal_(self.attention_conv.weight)

    def forward(self, x):
        # Upsample input
        x_up = self.up_block(x)

        # Transform skip connection
        x1 = self.conv_skip(self.skip)
        x2 = self.conv_up(x_up)

        # Add feature maps
        x = self.add(x1, x2)
        x = F.relu(x)  # Activation

        # Compute attention map
        x = self.attention_conv(x)
        x = self.sigmoid(x)

        # Apply attention to skip connection
        x = self.mul(self.skip, x)
        return x

class AttentionBlock3D(nn.Module):
    """3D Attention Block."""
    def __init__(self, filters: int, skip: torch.Tensor, stage: int, cols: int,
                 attention_activation: str = 'relu', activation: str = 'relu',
                 upsample_rate: tuple = (2,2)):
        super().__init__()
        self.filters = filters
        self.skip = skip
        self.upsample_rate = to_tuple(upsample_rate)

        self.up_block = UpRelu3DAttention(filters, activation=attention_activation, use_batchnorm=True)

        self.conv_skip = nn.Conv3d(skip.size(1), filters, kernel_size=1, padding="same")
        self.conv_up = nn.Conv3d(filters, filters, kernel_size=1, padding="same")

        self.attention_conv = nn.Conv3d(filters, 1, kernel_size=1, padding="same")
        self.sigmoid = nn.Sigmoid()

        self.add = torch.add
        self.mul = torch.mul

        nn.init.kaiming_normal_(self.conv_skip.weight)
        nn.init.kaiming_normal_(self.conv_up.weight)
        nn.init.kaiming_normal_(self.attention_conv.weight)

    def forward(self, x):
        x_up = self.up_block(x)

        x1 = self.conv_skip(self.skip)
        x2 = self.conv_up(x_up)

        x = self.add(x1, x2)
        x = F.relu(x)

        x = self.attention_conv(x)
        x = self.sigmoid(x)

        x = self.mul(self.skip, x)
        return x

class DeepSupervision(nn.Module):
    """Deep Supervision for multi-scale predictions."""
    def __init__(self, num_classes: int, activation: str = 'sigmoid'):
        super().__init__()
        self.num_classes = num_classes
        self.activation_fn = getattr(F, activation) if activation else None

    def forward(self, seg_branches: List[torch.Tensor]) -> List[torch.Tensor]:
        outputs = []
        for k, branch in enumerate(seg_branches):
            # Final conv to output channels
            temp = nn.Conv2d(branch.size(1), self.num_classes, kernel_size=1, padding="same")(branch)
            if self.activation_fn:
                temp = self.activation_fn(temp)
            outputs.append(temp)
        return outputs
