import sys
import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.utils import to_tuple
from typing import Callable, Union, List, Optional

EPSILON = torch.finfo(torch.float32).eps

def _calculate_volume_ml(tensor: torch.Tensor, target_channel: int, threshold: float, is_3d: bool = False) -> torch.Tensor:
    """
    Helper to calculate volume in ml (scaled by 1/1000).
    Tensor expected in NCHW or NCDHW format.
    """
    # Select the target channel and convert to binary based on threshold
    if is_3d:
        binary_tensor = (tensor[:, target_channel, ...] >= threshold).float()
    else: # 2D
        binary_tensor = (tensor[:, target_channel, ...] >= threshold).float()

    # Sum all voxels/pixels and divide by 1000
    return binary_tensor.sum() / 1000.0

def bce_vol_pytorch(y_true: torch.Tensor, y_pred: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
    """
    Binary Cross-Entropy + Volume squared error loss (2D).
    y_true/y_pred expected in NCHW format. Target channel is 1.
    """
    bce_loss = F.binary_cross_entropy(y_pred, y_true, reduction='mean') # Reduction mean because TF BCE is typically mean over batch

    # Calculate volumes. Assuming y_true/y_pred are (N, C, H, W)
    vol_y_true_ml = _calculate_volume_ml(y_true, target_channel=1, threshold=0.5) # Threshold won't apply to y_true
    vol_y_pred_ml = _calculate_volume_ml(y_pred, target_channel=1, threshold=0.5)

    err_vol = vol_y_true_ml - vol_y_pred_ml
    sq_err_vol = torch.mean(torch.pow(err_vol, 2))
    return bce_loss + (sq_err_vol / batch_size).float()

def vol_pytorch(y_true: torch.Tensor, y_pred: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
    """
    Volume squared error metric (2D).
    y_true/y_pred expected in NCHW format. Target channel is 1.
    """
    vol_y_true_ml = _calculate_volume_ml(y_true, target_channel=1, threshold=0.5)
    vol_y_pred_ml = _calculate_volume_ml(y_pred, target_channel=1, threshold=0.5)

    err_vol = vol_y_true_ml - vol_y_pred_ml
    sq_err_vol = torch.mean(torch.pow(err_vol, 2))
    return (sq_err_vol / batch_size).float()

def bce_vol_3D_pytorch(y_true: torch.Tensor, y_pred: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
    """
    Binary Cross-Entropy + Volume squared error loss (3D).
    y_true/y_pred expected in NCDHW format. Target channel is 1.
    """
    bce_loss = F.binary_cross_entropy(y_pred, y_true, reduction='mean')

    vol_y_true_ml = _calculate_volume_ml(y_true, target_channel=1, threshold=0.75, is_3d=True)
    vol_y_pred_ml = _calculate_volume_ml(y_pred, target_channel=1, threshold=0.75, is_3d=True)

    err_vol = vol_y_true_ml - vol_y_pred_ml
    sq_err_vol = torch.mean(torch.pow(err_vol, 2))
    return bce_loss + (sq_err_vol / batch_size).float()

def vol_3D_pytorch(y_true: torch.Tensor, y_pred: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
    """
    Volume squared error metric (3D).
    y_true/y_pred expected in NCDHW format. Target channel is 1.
    """
    vol_y_true_ml = _calculate_volume_ml(y_true, target_channel=1, threshold=0.5, is_3d=True)
    vol_y_pred_ml = _calculate_volume_ml(y_pred, target_channel=1, threshold=0.5, is_3d=True)

    err_vol = vol_y_true_ml - vol_y_pred_ml
    sq_err_vol = torch.mean(torch.pow(err_vol, 2))
    return (sq_err_vol / batch_size).float()

class BinaryFocalLoss(nn.Module):
    """
    Binary form of focal loss.
    FL(p_t) = -alpha * (1 - p_t)**gamma * log(p_t)
    where p = sigmoid(x), p_t = p or 1 - p depending on if the label is 1 or 0, respectively.
    """
    def __init__(self, gamma: float = 2., alpha: float = .25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        y_true = y_true.float() # Ensure y_true is float
        
        # Clip y_pred to prevent log(0)
        y_pred = torch.clamp(y_pred, EPSILON, 1.0 - EPSILON)

        # Calculate p_t
        p_t = torch.where(y_true == 1, y_pred, 1 - y_pred)
        
        # Calculate alpha_t
        alpha_factor = torch.full_like(y_true, self.alpha)
        alpha_t = torch.where(y_true == 1, alpha_factor, 1 - alpha_factor)

        # Calculate cross entropy
        cross_entropy = -torch.log(p_t)
        
        # Calculate weight
        weight = alpha_t * torch.pow((1 - p_t), self.gamma)
        
        # Calculate focal loss
        loss = weight * cross_entropy
        
        # Sum the losses and then mean over the batch
        # Assuming original TF code meant mean over batch for total loss
        return loss.mean() # Originally backend.mean(backend.sum(loss, axis=1))

class CategoricalFocalLoss(nn.Module):
    """
    Softmax version of focal loss.
    FL = sum_c -alpha * (1 - p_o,c)^gamma * y_o,c * log(p_o,c)
    """
    def __init__(self, alpha: Union[list, np.ndarray, torch.Tensor], gamma: float = 2.):
        super().__init__()
        if not isinstance(alpha, torch.Tensor):
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        else:
            self.alpha = alpha.float()
        self.gamma = gamma

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_true needs to be one-hot encoded for categorical focal loss
        # y_pred should be probabilities (after softmax)

        # Clip y_pred to prevent NaN's and Inf's
        y_pred = torch.clamp(y_pred, EPSILON, 1.0 - EPSILON)

        # Calculate Cross Entropy
        # -y_true * log(y_pred)
        cross_entropy = -y_true * torch.log(y_pred)

        # Calculate Focal Loss
        # alpha * (1 - y_pred)^gamma * cross_entropy
        loss = self.alpha * torch.pow(1 - y_pred, self.gamma) * cross_entropy

        # Compute mean loss in mini_batch
        # Original TF: backend.mean(backend.sum(loss, axis=-1))
        # Sum over classes, then mean over batch and spatial dimensions
        # Assuming y_pred is (N, C, H, W) or (N, C, D, H, W)
        reduce_axes = tuple(range(1, len(y_pred.shape))) # Sum over C, H, W (or D, H, W) for each batch item
        loss = torch.sum(loss, dim=reduce_axes)
        return torch.mean(loss)

def fcl_vol_3D_pytorch(y_true, y_pred, batch_size=16):
    """Binary focal loss + volume MSE for 3D data (channel 1)"""
    focal_loss = BinaryFocalLoss()
    
    # Volume calculation for channel 1
    vol_true = y_true[:, 1].sum() / 1000  # Sum all spatial dims
    vol_pred = (y_pred[:, 1] >= 0.75).float().sum() / 1000
    
    # Volume error
    err_vol = vol_true - vol_pred
    sq_err_vol = (err_vol ** 2).mean()  # Already a scalar
    
    return focal_loss(y_pred, y_true) + (sq_err_vol / batch_size)

def bce_vol_3lbl_pytorch(y_true, y_pred, batch_size=16):
    """BCE loss + volume MSE for channels 2 & 3"""
    # Binary cross entropy
    bce_loss = F.binary_cross_entropy(y_pred, y_true)
    
    # Volume calculations
    vol_true = (y_true[:, 2] + y_true[:, 3]).sum() / 1000
    vol_pred_grw = (y_pred[:, 2] >= 0.25).float().sum() / 1000
    vol_pred_stb = (y_pred[:, 3] >= 0.25).float().sum() / 1000
    vol_pred = vol_pred_grw + vol_pred_stb
    
    # Volume error
    err_vol = vol_true - vol_pred
    sq_err_vol = (err_vol ** 2).mean()
    
    return bce_loss + (sq_err_vol / batch_size)

def vol_3lbl_pytorch(y_true, y_pred, batch_size=16):
    """Volume MSE metric for channels 2 & 3"""
    vol_true = (y_true[:, 2] + y_true[:, 3]).sum() / 1000
    vol_pred_grw = (y_pred[:, 2] >= 0.25).float().sum() / 1000
    vol_pred_stb = (y_pred[:, 3] >= 0.25).float().sum() / 1000
    
    err_vol = vol_true - (vol_pred_grw + vol_pred_stb)
    sq_err_vol = (err_vol ** 2).mean()
    
    return sq_err_vol / batch_size

# Calculate Dice coefficient score
# https://github.com/jocicmarko/ultrasound-nerve-segmentation/blob/master/train.py#L19
def dice_numpy(y_true, y_pred, smooth=1e-7):
    intersection = np.sum(y_true * y_pred)
    return (2. * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred) + smooth)

def dice_coef_pytorch(y_true: torch.Tensor, y_pred: torch.Tensor, smooth: float = 1e-7) -> torch.Tensor:
    """
    Calculate Dice coefficient.
    Args:
        y_true (torch.Tensor): Ground truth tensor.
        y_pred (torch.Tensor): Predicted tensor.
        smooth (float): Smoothing factor to prevent division by zero.
    Returns:
        torch.Tensor: Dice coefficient.
    """
    y_true_f = y_true.flatten()
    y_pred_f = y_pred.flatten()
    intersection = (y_true_f * y_pred_f).sum()
    return (2. * intersection + smooth) / (y_true_f.sum() + y_pred_f.sum() + smooth)

# Calculate Dice coefficient loss
def dice_coef_loss_pytorch(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Calculate Dice coefficient loss.
    Args:
        y_true (torch.Tensor): Ground truth tensor.
        y_pred (torch.Tensor): Predicted tensor.
    Returns:
        torch.Tensor: Dice coefficient loss.
    """
    return 1 - dice_coef_pytorch(y_true, y_pred)

def squared_dice_loss_pytorch(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Calculate Squared Dice coefficient loss.
    Args:
        y_true (torch.Tensor): Ground truth tensor.
        y_pred (torch.Tensor): Predicted tensor.
    Returns:
        torch.Tensor: Squared Dice coefficient loss.
    """
    return (1 - dice_coef_pytorch(y_true, y_pred)) ** 2

def soft_dice_pytorch(net_output: torch.Tensor, gt: torch.Tensor, smooth: float = 1.,
                       smooth_in_nom: float = 1., square_nominator: bool = False,
                       square_denom: bool = False) -> torch.Tensor:
    """
    Soft Dice loss as per the provided TensorFlow code.
    Args:
        net_output (torch.Tensor): Network output (e.g., logits or probabilities).
        gt (torch.Tensor): Ground truth.
        smooth (float): Denominator smoothing factor.
        smooth_in_nom (float): Nominator smoothing factor.
        square_nominator (bool): Whether to square the intersection in the nominator.
        square_denom (bool): Whether to square terms in the denominator.
    Returns:
        torch.Tensor: Soft Dice loss.
    """
    # Assuming batch dimension is 0
    axes = tuple(range(2, len(net_output.size()))) # Reduce all dims except batch and channel (N, C, D, H, W) or (N, C, H, W)

    if square_nominator:
        intersect = torch.sum((net_output * gt) ** 2, dim=axes, keepdim=False)
    else:
        intersect = torch.sum(net_output * gt, dim=axes, keepdim=False)

    if square_denom:
        denom = torch.sum(net_output ** 2 + gt ** 2, dim=axes, keepdim=False)
    else:
        denom = torch.sum(net_output + gt, dim=axes, keepdim=False)

    # Note: TF code uses `.mean()` after the `1 - numerator / denominator` structure.
    # Here, `(- ...).mean()` indicates it's treating it as a loss to minimize.
    result = (- ((2 * intersect + smooth_in_nom) / (denom + smooth))).mean()
    return result

def multiclass_weighted_dice_loss_pytorch(class_weights: Union[list, np.ndarray, torch.Tensor]) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """
    Weighted Dice loss for multi-class image segmentation with one-hot encoded masks.
    """
    if not isinstance(class_weights, torch.Tensor):
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    else:
        class_weights_tensor = class_weights.float()

    def cat_weighted_dice_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_true/y_pred expected NCHW or NCDHW, C is num_classes
        
        # Reshape class_weights for broadcasting across spatial dimensions
        # class_weights_tensor shape: (N_CLASSES)
        # We need (1, N_CLASSES, 1, 1) or (1, N_CLASSES, 1, 1, 1)
        
        # Ensure y_true/y_pred are floats
        y_true = y_true.float()
        y_pred = y_pred.float()

        # Reduce all axis but batch (0) and class (1)
        axis_to_reduce = tuple(range(2, len(y_pred.shape))) # e.g., (2,3) for 2D, (2,3,4) for 3D

        # Numerator: 2. * sum(y_true * y_pred * class_weights)
        # Class weights need to broadcast. Assuming class_weights are already in the correct order (C,)
        # PyTorch broadcast from (C,) to (N, C, H, W) is direct
        numerator = y_true * y_pred * class_weights_tensor.view(1, -1, *([1]*(len(y_pred.shape)-2)))
        numerator = 2. * torch.sum(numerator, dim=axis_to_reduce)

        # Denominator: sum((y_true + y_pred) * class_weights)
        denominator = (y_true + y_pred) * class_weights_tensor.view(1, -1, *([1]*(len(y_pred.shape)-2)))
        denominator = torch.sum(denominator, dim=axis_to_reduce)

        # Add a small epsilon to denominator to prevent division by zero
        return 1 - (numerator / (denominator + EPSILON)).mean() # Mean over classes and batch

    return cat_weighted_dice_loss

def multiclass_weighted_squared_dice_loss_pytorch(class_weights: Union[list, np.ndarray, torch.Tensor]) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """
    Weighted squared Dice loss for multi-class image segmentation with one-hot encoded masks.
    """
    if not isinstance(class_weights, torch.Tensor):
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    else:
        class_weights_tensor = class_weights.float()

    def cat_weighted_squared_dice_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        y_true = y_true.float()
        y_pred = y_pred.float()
        
        axis_to_reduce = tuple(range(2, len(y_pred.shape)))

        numerator = y_true * y_pred * class_weights_tensor.view(1, -1, *([1]*(len(y_pred.shape)-2)))
        numerator = 2. * torch.sum(numerator, dim=axis_to_reduce)

        denominator = (y_true**2 + y_pred**2) * class_weights_tensor.view(1, -1, *([1]*(len(y_pred.shape)-2)))
        denominator = torch.sum(denominator, dim=axis_to_reduce)

        return 1 - (numerator / (denominator + EPSILON)).mean()

    return cat_weighted_squared_dice_loss

def multiclass_weighted_cross_entropy_pytorch(class_weights: List[float], is_logits: bool = False) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """
    Multi-class weighted cross entropy.
    WCE(p, p̂) = −Σp*log(p̂)*class_weights
    """
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

    def loss_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_true/y_pred expected NCHW or NCDHW, C is num_classes
        # y_true is one-hot encoded.

        # Ensure y_true is float
        y_true = y_true.float()

        if is_logits:
            y_pred = F.softmax(y_pred, dim=1) # Softmax along the class dimension (C)

        y_pred = torch.clamp(y_pred, EPSILON, 1.0 - EPSILON) # Clip predictions

        # p * log(p̂) * class_weights
        # class_weights_tensor shape: (N_CLASSES)
        # y_true/y_pred shape: (N, N_CLASSES, H, W)
        # Need to reshape class_weights to (1, N_CLASSES, 1, 1) for broadcasting
        
        # TF `wce_loss = y_true * backend.log(y_pred) * class_weights` implicitly broadcasts
        # PyTorch needs explicit reshape if dimensions are mismatched
        wce_loss = y_true * torch.log(y_pred) * class_weights_tensor.view(1, -1, *([1]*(len(y_pred.shape)-2)))

        # Average over each data point/image in batch
        # Original TF: backend.mean(wce_loss, axis=axis_to_reduce)
        axis_to_reduce = tuple(range(1, len(wce_loss.shape))) # Mean over C, H, W (or D, H, W)
        wce_loss = torch.mean(wce_loss, dim=axis_to_reduce)

        return -wce_loss.mean() # Mean over batch dimension for final scalar loss

    return loss_fn

def loss_for_2branches_pytorch() -> Callable[[List[torch.Tensor], List[torch.Tensor]], torch.Tensor]:
    """Combines binary focal loss for two branches."""
    bfl = BinaryFocalLoss(gamma=2., alpha=.25) # Using our PyTorch BinaryFocalLoss

    def loss_2branches(y_pred: List[torch.Tensor], y_true: List[torch.Tensor]) -> torch.Tensor:
        # y_true and y_pred are lists of tensors, one for each branch
        y_true_1, y_true_2 = y_true[0], y_true[1]
        y_pred_1, y_pred_2 = y_pred[0], y_pred[1]

        loss_l1 = bfl(y_pred_1, y_true_1)
        loss_l2 = bfl(y_pred_2, y_true_2)

        return (loss_l1 + loss_l2) / 2

    return loss_2branches


def loss_for_3branches_v2_pytorch(alpha: Union[list, np.ndarray]) -> Callable[[List[torch.Tensor], List[torch.Tensor]], torch.Tensor]:
    """Combines binary focal loss for two branches and categorical focal loss for a third (summed)."""
    alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
    bfl = BinaryFocalLoss(gamma=2., alpha=.25)
    fcl = CategoricalFocalLoss(alpha=alpha_tensor, gamma=2.)

    def loss_3branches_v2(y_pred: List[torch.Tensor], y_true: List[torch.Tensor]) -> torch.Tensor:
        y_true_1, y_true_2, y_true_3 = y_true[0], y_true[1], y_true[2]
        y_pred_1, y_pred_2, y_pred_3 = y_pred[0], y_pred[1], y_pred[2]

        loss_l1 = bfl(y_pred_1, y_true_1)
        loss_l2 = bfl(y_pred_2, y_true_2)
        loss_l3 = fcl(y_pred_3, y_true_3)

        return loss_l1 + loss_l2 + loss_l3 # For `loss_for_3branches_v2` (summed)

    return loss_3branches_v2

def loss_for_3branches_pytorch(alpha: Union[list, np.ndarray]) -> Callable[[List[torch.Tensor], List[torch.Tensor]], torch.Tensor]:
    """Combines binary focal loss for two branches and categorical focal loss for a third."""
    alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
    bfl = BinaryFocalLoss(gamma=2., alpha=.25)
    fcl = CategoricalFocalLoss(alpha=alpha_tensor, gamma=2.)

    def loss_3branches(y_pred: List[torch.Tensor], y_true: List[torch.Tensor]) -> torch.Tensor:
        y_true_1, y_true_2, y_true_3 = y_true[0], y_true[1], y_true[2]
        y_pred_1, y_pred_2, y_pred_3 = y_pred[0], y_pred[1], y_pred[2]

        # For loss_l1 and loss_l2, assuming TF's bfcl `backend.mean(backend.sum(bfcl(y_true, y_pred), axis=-1))`
        # meant sum over channels/spatial, then mean over batch.
        # Our `BinaryFocalLoss` returns a mean over the entire tensor.
        # If the BFCL in TFA was just `mean` over all elements in the input tensors:
        loss_l1 = bfl(y_pred_1, y_true_1)
        loss_l2 = bfl(y_pred_2, y_true_2)
        loss_l3 = fcl(y_pred_3, y_true_3) # Categorical focal loss

        # Original TF had `avg = loss_l1 + loss_l2 + loss_l3` (v2) and `avg = (loss_l1 + loss_l2 + loss_l3) / 3` (v1)
        # I'll provide both. Let's make it the summed version first for `loss_for_3branches_v2`
        # and averaged for `loss_for_3branches` as per the source.
        # The v1 TF code explicitly takes `backend.mean(backend.sum(bfcl(...), axis=-1))` for l1, l2.
        # This implies it was not a scalar from `bfcl` directly, so my `BinaryFocalLoss` might need adjustment
        # for batch-wise sum. Let's make `BinaryFocalLoss` return the sum over features and mean over batch.

        # Re-check: tfa.losses.SigmoidFocalCrossEntropy returns a tensor of losses, usually one per sample in batch.
        # So sum then mean for whole batch is `loss.mean()`.
        # `backend.mean(backend.sum(loss, axis=-1))` in TF context means sum over classes for each pixel, then mean over spatial dims and batch.
        # My BinaryFocalLoss sums over all dimensions and takes mean, which is equivalent to `mean(sum(loss, axis=-1))` IF `axis=-1` is the classes/features dim.
        # For a standard binary segmentation, `y_true, y_pred` are `(N, H, W, 1)`. `axis=-1` is the `1`.
        # So `sum(..., axis=-1)` is sum over the last dimension (channels), giving `(N, H, W)`.
        # Then `mean` over that. This is just `F.binary_cross_entropy(..., reduction='mean')`.
        # My BinaryFocalLoss's forward `loss.mean()` should be equivalent for single-channel binary focal loss.
        
        # For multi-branch context, assuming each `y_true_i` and `y_pred_i` might have different shapes or meanings.
        # For now, let's keep my BinaryFocalLoss and CategoricalFocalLoss returning scalar means.

        return (loss_l1 + loss_l2 + loss_l3) / 3 # For `loss_for_3branches` (averaged)

    return loss_3branches

def mseVol_categorical_focal_loss_pytorch(alpha, gamma=2.):
    """
    Combines categorical focal loss with MSE of foreground volume.
    
    Args:
        alpha (list/np.ndarray): Class weighting factors (size = num_classes)
        gamma (float): Focal loss focusing parameter (default=2)
        
    Returns:
        callable loss function: (y_pred, y_true) -> combined_loss
    """
    alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
    
    def loss_fn(y_pred, y_true):
        """
        Shape assumptions:
        - y_true: (N, C, H, W) or (N, C, D, H, W) 
        - y_pred: (N, C, H, W) or (N, C, D, H, W)
        """
        EPSILON = torch.finfo(y_pred.dtype).eps
        
        # --- Focal Loss Calculation ---
        # Clip predictions to avoid log(0)
        y_pred_clipped = torch.clamp(y_pred, EPSILON, 1. - EPSILON)
        
        # Cross entropy: -y_true * log(y_pred)
        cross_entropy = -y_true * torch.log(y_pred_clipped)
        
        # Focal loss weighting
        focal_weight = alpha_tensor * torch.pow(1. - y_pred_clipped, gamma)
        
        # Combine terms and reduce
        focal_loss = focal_weight * cross_entropy
        focal_loss = torch.mean(torch.sum(focal_loss, dim=1))  # Sum over classes, mean over batch+spatial
        
        # --- Volume MSE Calculation ---
        N = y_true.shape[0]
        
        # Get class indices (argmax over channels dim=1)
        y_true_classes = torch.argmax(y_true, dim=1)  # Shape: (N, H, W) or (N, D, H, W)
        y_pred_classes = torch.argmax(y_pred, dim=1)
        
        # Count voxels where class > 1 (assuming background=0, other classes=1+)
        y_true_vol = (y_true_classes > 1).float()  # (N, H, W) with 1s for foreground
        y_pred_vol = (y_pred_classes > 1).float()
        
        # Sum over spatial dimensions and scale by 1/1000
        spatial_dims = tuple(range(2, len(y_true.shape)))  # (2,3) for 2D, (2,3,4) for 3D
        y_true_vol = torch.sum(y_true_vol, dim=spatial_dims) / 1000.0  # (N,)
        y_pred_vol = torch.sum(y_pred_vol, dim=spatial_dims) / 1000.0  # (N,)
        
        # Calculate mean squared error
        mse_vol = F.mse_loss(y_pred_vol, y_true_vol)
        
        # --- Combined Loss ---
        return mse_vol * focal_loss
    
    return loss_fn

def mse_vol_loss_pytorch() -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Mean Squared Error of Volume loss."""
    def mse_vol_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_true/y_pred assumed NCHW or NCDHW, C is num_classes
        N = y_true.shape[0] # Batch size
        C = y_true.shape[1] # Number of classes

        # labels for 'y_true'
        y_true_n_class = convert_from_1hot_pt(y_true, num_class=C)
        y_pred_n_class = convert_from_1hot_pt(y_pred, num_class=C)

        # TF code `backend.greater(y_true_n_class,1)` means classes 2 and above are considered.
        # This targets specific foreground classes (e.g., if class 0 is background, class 1 is another,
        # and 2+ are the main foreground).
        # TF had / 1000 after cast to uint8. This implicitly scales volume.
        # Here: we cast to float directly and apply the scaling.
        
        # TF: tf.cast(backend.greater(y_true_n_class,1), tf.uint8) / 1000
        # PyTorch:
        y_true_vol = (y_true_n_class > 1).float() / 1000.0
        y_pred_vol = (y_pred_n_class > 1).float() / 1000.0

        # Mean squared error, then sum over spatial dims (if any), then mean over batch
        # TF had `tf.reduce_sum(tf.math.square(y_true_vol - y_pred_vol)) / N`
        # This is `(diff**2).sum() / N`. If volumes were scalars for each batch item, this is simple.
        # But `y_true_vol` is still a spatial tensor. Need to sum spatial first, then square, then mean over batch.
        
        # Calculate volume for each sample in the batch
        # tf.reduce_sum on a spatial tensor implicitly flattens and sums.
        # PyTorch: sum over all spatial dims (H, W or D, H, W)
        spatial_dims = tuple(range(1, len(y_true_vol.shape)))
        y_true_vol_per_sample = y_true_vol.sum(dim=spatial_dims)
        y_pred_vol_per_sample = y_pred_vol.sum(dim=spatial_dims)

        mse_vol = F.mse_loss(y_pred_vol_per_sample, y_true_vol_per_sample, reduction='mean') # Mean over batch

        return mse_vol
    return mse_vol_loss

def convert_from_1hot_pt(label: torch.Tensor, to_float: bool = False, batch_size: int = 16, num_class: int = 4, height: int = 256, width: int = 256, depth: Optional[int] = None) -> torch.Tensor:
    """
    Converts one-hot encoded tensor to class indices.
    Label expected in NCHW or NCDHW.
    """
    N = label.shape[0]
    C = label.shape[1] # Class dimension is 1
    
    # Flatten spatial and channel dimensions for argmax, keeping batch
    # Example: (N, C, H, W) -> (N, C, H*W) -> (N, H*W, C) if permute for argmax
    # Or simply argmax along C dimension:
    
    # Original TF: reshape to [N * H * W, C], then argmax over C
    # PyTorch argmax on dim=1 (class dim) works directly on (N, C, ...)
    label_n_class = torch.argmax(label, dim=1) # Result shape (N, H, W) or (N, D, H, W)

    if to_float:
        # This part of the TF code was weirdly re-casting the argmax result as float
        # based on the value in the flat array. Simplest is to just convert the argmax result.
        return label_n_class.float()
    else:
        return label_n_class.long() # Return as long for indices

def mse_4vol_pytorch(dim: int = 1, batch_size: int = 16) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Mean Squared Error of 4 volumes (using count_nonzero on thresholded classes)."""
    self_dim = dim # This seems to be another scaling factor, distinct from 1/1000

    def loss_mse_4vol(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_true/y_pred assumed NCHW or NCDHW, C is num_classes
        N = y_true.shape[0]
        C = y_true.shape[1]
        H = y_true.shape[-2]
        W = y_true.shape[-1]
        
        y_true_f1hot = convert_from_1hot_pt(y_true, batch_size=N, num_class=C, height=H, width=W)
        y_pred_f1hot = convert_from_1hot_pt(y_pred, batch_size=N, num_class=C, height=H, width=W)
        
        # TF: `tf.math.greater_equal(y_true_f1hot, 2)` means check for classes 2 and 3 and so on.
        # `tf.math.count_nonzero(..., axis=1)` seems like it's counting pixels per class per batch sample.
        # This counts elements > 0 on axis=1, then sums over axis=1, then multiplies.
        # y_true_f1hot is (N, H, W) or (N, D, H, W)
        
        # Example for `tf.math.count_nonzero(tf.math.greater_equal(y_true_f1hot, 2), axis=1)`:
        # If y_true_f1hot is (N, H, W), and you check `y_true_f1hot >= 2` (boolean mask),
        # then `count_nonzero` on `axis=1` means sum over H. This doesn't make sense if it's counting *pixels*.
        # TF's count_nonzero on a specific axis sums across that axis.
        # The axis=1 after `greater_equal` suggests `tf.shape(y_true_f1hot)` is `(N, D_or_H, H_or_W)`.
        # Assuming `y_true_f1hot` is `(N, spatial_dim_1, spatial_dim_2, ...)` from `convert_from_1hot_pt`
        
        # Let's assume `y_true_f1hot` is `(N, H, W)` for 2D, or `(N, D, H, W)` for 3D.
        # The `axis=1` in `count_nonzero` suggests summing over the first spatial dimension (e.g., H in 2D, D in 3D).
        # This seems like a typo in original TF, or `y_true_f1hot` has a different structure.
        # If the intent is to get the total number of pixels/voxels for classes >= 2 for each sample in the batch,
        # then it should sum across all spatial dimensions.
        
        # Let's interpret `tf.math.reduce_sum(tf.math.count_nonzero(..., axis=1), axis=1)`
        # TF's `count_nonzero` with `axis` argument: `tf.count_nonzero(x, axis=axis)` returns the count of non-zero values across `axis`.
        # If `y_true_f1hot` is `(N, H, W)`, and we check `y_true_f1hot >= 2`, this is `(N, H, W)` boolean.
        # `count_nonzero(..., axis=1)` would result in `(N, W)`.
        # Then `reduce_sum(..., axis=1)` would result in `(N,)`. This seems plausible.
        
        # PyTorch:
        # (N, H, W) for 2D, (N, D, H, W) for 3D
        # For classes >= 2 (assuming 0-indexed classes), get boolean mask
        mask_true = (y_true_f1hot >= 2)
        mask_pred = (y_pred_f1hot >= 2)

        # Count true elements for each batch sample. Sum across all spatial dimensions.
        # This gives a scalar for each sample in the batch: (N,)
        vol_real_per_sample = mask_true.float().sum(dim=tuple(range(1, mask_true.ndim)))
        vol_pred_per_sample = mask_pred.float().sum(dim=tuple(range(1, mask_pred.ndim)))

        # Convert to ml and multiply by `self_dim` (another scaling factor)
        vol_real = (vol_real_per_sample / 1000.0) * self_dim
        vol_pred = (vol_pred_per_sample / 1000.0) * self_dim
        
        mse_vol = F.mse_loss(vol_pred, vol_real, reduction='mean') # TF uses `mean_squared_error` which is mean

        return mse_vol
    return loss_mse_4vol

def categorical_focal_loss_with_mse_4vol_pytorch(
    alpha: Union[list, np.ndarray], batch_size: int = 16, height: int = 256, width: int = 256,
    gamma: float = 2., dim: int = 1, beta: float = 1.
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Combines Categorical Focal Loss with MSE of 4 volumes."""
    alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
    self_dim = dim
    self_beta = beta
    num_class = len(alpha)

    fcl_loss = CategoricalFocalLoss(alpha=alpha_tensor, gamma=gamma)
    mse_4vol_metric = mse_4vol_pytorch(dim=self_dim, batch_size=batch_size)

    def cat_focal_loss_with_mse_4vol(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_true/y_pred are (N, C, H, W) or (N, C, D, H, W)
        
        focal_loss = fcl_loss(y_pred, y_true) # This is already a scalar mean
        
        # Pass full tensors to mse_4vol_metric, it will handle internal dimensions
        mse_vol = mse_4vol_metric(y_pred, y_true)

        return focal_loss + self_beta * mse_vol.float()

    return cat_focal_loss_with_mse_4vol

def categorical_focal_loss_wStroke_mse_4vol_pytorch(
    alpha: Union[list, np.ndarray], batch_size: int = 16, height: int = 256, width: int = 256,
    gamma: float = 2., dim: int = 1, beta: float = 1.
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """
    Combines Categorical Focal Loss with MSE of 4 volumes, specifically for Stroke WMH (white matter hyperintensities).
    Assumes first 4 channels for WMH calculation.
    """
    alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
    self_dim = dim
    self_beta = beta
    # num_class = len(alpha) # This is for total output classes, not necessarily WMH classes

    fcl_loss = CategoricalFocalLoss(alpha=alpha_tensor, gamma=gamma)
    
    # Use internal helper for MSE part
    def _stroke_mse_4vol_metric(y_pred_full, y_true_full):
        # Extract WMH channels. TF used `tf.gather(y_true, [0,1,2,3], axis=-1)` meaning last dim.
        # PyTorch uses `index_select` or direct slicing on channel dim (dim=1).
        
        # TF: `[0,1,2,3]` assumes one-hot encoding on the LAST dimension.
        # PyTorch assumes one-hot on CHANNEL dimension (`dim=1`).
        # So we need to select classes/channels 0,1,2,3 from the input tensor.
        
        # Assuming y_true_full is (N, C, H, W)
        true_wmh_1hot_pt = y_true_full[:, 0:4, ...] # Select first 4 channels
        pred_wmh_1hot_pt = y_pred_full[:, 0:4, ...] # Select first 4 channels

        # The subsequent `convert_from_1hot_tf` expects `num_class` for the *sliced* tensor.
        # So num_class for these will be 4.
        
        N = y_true_full.shape[0]
        H = y_true_full.shape[-2]
        W = y_true_full.shape[-1]
        
        y_true_f1hot = convert_from_1hot_pt(true_wmh_1hot_pt, batch_size=N, num_class=4, height=H, width=W)
        y_pred_f1hot = convert_from_1hot_pt(pred_wmh_1hot_pt, batch_size=N, num_class=4, height=H, width=W)

        # Same volume calculation as mse_4vol_pytorch
        mask_true = (y_true_f1hot >= 2)
        mask_pred = (y_pred_f1hot >= 2)

        vol_real_per_sample = mask_true.float().sum(dim=tuple(range(1, mask_true.ndim)))
        vol_pred_per_sample = mask_pred.float().sum(dim=tuple(range(1, mask_pred.ndim)))

        vol_real = (vol_real_per_sample / 1000.0) * self_dim
        vol_pred = (vol_pred_per_sample / 1000.0) * self_dim
        
        return F.mse_loss(vol_pred, vol_real, reduction='mean')

    def cat_focal_loss_wStroke_mse_4vol(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        focal_loss = fcl_loss(y_pred, y_true)
        mse_vol = _stroke_mse_4vol_metric(y_pred, y_true)
        return focal_loss + self_beta * mse_vol.float()

    return cat_focal_loss_wStroke_mse_4vol

def categorical_focal_loss_with_mse_4vol_ooi_pytorch(
    alpha: Union[list, np.ndarray], batch_size: int = 16, height: int = 256, width: int = 256,
    gamma: float = 2., dim: int = 1, betha: float = 1., delta: float = 1., theta: float = 1., bce: float = 1.
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Combines Categorical Focal Loss with MSE of 4 volumes and an Out-of-Interval penalty."""
    alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
    self_gamma = gamma
    self_dim = dim
    self_bce = bce
    self_betha = betha
    self_delta = delta
    num_class = len(alpha)
    self_theta = 1. if theta > 0 else 0. # If theta > 0, use 1; else 0

    fcl_loss = CategoricalFocalLoss(alpha=alpha_tensor, gamma=gamma)
    
    def cat_focal_loss_with_mse_4vol_ooi(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_true/y_pred are (N, C, H, W) or (N, C, D, H, W)
        N = y_true.shape[0]
        C = y_true.shape[1]
        H = y_true.shape[-2]
        W = y_true.shape[-1]

        focal = fcl_loss(y_pred, y_true) # This is already a scalar mean

        # MSE for Volume
        y_true_f1hot = convert_from_1hot_pt(y_true, batch_size=N, num_class=C, height=H, width=W)
        y_pred_f1hot = convert_from_1hot_pt(y_pred, batch_size=N, num_class=C, height=H, width=W)
        
        mask_true_vol = (y_true_f1hot >= 2)
        mask_pred_vol = (y_pred_f1hot >= 2)

        vol_real_per_sample = mask_true_vol.float().sum(dim=tuple(range(1, mask_true_vol.ndim)))
        vol_pred_per_sample = mask_pred_vol.float().sum(dim=tuple(range(1, mask_pred_vol.ndim)))

        vol_real = (vol_real_per_sample / 1000.0) * self_dim
        vol_pred = (vol_pred_per_sample / 1000.0) * self_dim
        
        # Standard MSE of volume
        mse_vol_standard = F.mse_loss(vol_pred, vol_real, reduction='mean') # For later reference, not used directly in final sum here

        # MinVE calculation: selects classes [0,1,3] from pred for volume
        # TF: `tf.gather(y_pred, [0,1,3], axis=-1)` on original tensor for specific classes.
        # PyTorch: `y_pred[:, [0,1,3], ...]`
        minve_pred_1hot_pt = y_pred[:, [0,1,3], ...]
        minve_pred_f1hot_pt = convert_from_1hot_pt(minve_pred_1hot_pt, batch_size=N, num_class=3, height=H, width=W)
        
        # TF `tf.math.equal(minve_pred_f1hot_tf, 2)` means it's checking for class 2 specifically.
        # This needs to be carefully evaluated against the original TF logic.
        # If it means pixels where argmax is exactly 2, that's what it means.
        minve_vol_pred_per_sample = (minve_pred_f1hot_pt == 2).float().sum(dim=tuple(range(1, minve_pred_f1hot_pt.ndim)))
        minve_vol_pred = (minve_vol_pred_per_sample / 1000.0) * self_dim

        # MaxVE calculation: selects classes [0,2,3] from pred for volume
        maxve_pred_1hot_pt = y_pred[:, [0,2,3], ...]
        maxve_pred_f1hot_pt = convert_from_1hot_pt(maxve_pred_1hot_pt, batch_size=N, num_class=3, height=H, width=W)
        
        # TF `tf.math.count_nonzero(maxve_pred_f1hot_tf, axis=1)` if interpreted as nonzero pixel count of *any* class in sliced tensor.
        # If class 0 is background, then nonzero might imply foreground.
        # Assuming `count_nonzero` on the `argmax` result counts any foreground classes (non-zero `argmax` value).
        maxve_vol_pred_per_sample = (maxve_pred_f1hot_pt != 0).float().sum(dim=tuple(range(1, maxve_pred_f1hot_pt.ndim)))
        maxve_vol_pred = (maxve_vol_pred_per_sample / 1000.0) * self_dim

        # IS Out of Interval (OOI) calculation
        larger_than_maxve = (vol_real > maxve_vol_pred)
        smaller_than_minve = (vol_real < minve_vol_pred)
        
        # OOI factor (weight) for MSE: (tf.cast(logical_or(...), tf.float64) * self_delta) + self_theta
        # Ensure correct dtype for multiplication
        out_of_interval_mask = (larger_than_maxve | smaller_than_minve).float() # boolean to float 0 or 1
        out_of_interval_factor = (out_of_interval_mask * self_delta) + self_theta
        
        # mse_vol_ooi = tf.math.reduce_mean(tf.math.multiply((vol_real - vol_pred), out_of_interval) ** 2)
        # This multiplies the per-sample squared error by the OOI factor, then averages over batch.
        mse_vol_diff_per_sample = (vol_real - vol_pred) # (N,)
        mse_vol_ooi = torch.mean( (mse_vol_diff_per_sample * out_of_interval_factor) ** 2 )

        # OOI binary cross-entropy (penalty for being out of interval)
        # TF `tf.keras.metrics.binary_crossentropy(tf.zeros((out_of_interval.shape[0],), tf.float32), tf.cast(ooi, tf.float32))`
        # This is BCE between a vector of zeros (target) and a vector of 0/1 (prediction `ooi`).
        # This penalizes `ooi` being 1 (out of interval). If `ooi` is 1, BCE(0,1) is high. If `ooi` is 0, BCE(0,0) is 0.
        ooi_target = torch.zeros_like(out_of_interval_mask)
        bce_vol_ooi = F.binary_cross_entropy(out_of_interval_mask, ooi_target, reduction='mean') # No sigmoid needed as input is 0/1

        return focal + self_betha * mse_vol_ooi.float() + self_bce * bce_vol_ooi.float()

    return cat_focal_loss_with_mse_4vol_ooi


def categorical_focal_loss_wStroke_mse_4vol_ooi_pytorch(
    alpha: Union[list, np.ndarray], batch_size: int = 16, height: int = 256, width: int = 256,
    gamma: float = 2., dim: int = 1, betha: float = 1., delta: float = 1., theta: float = 1., bce: float = 1.
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Combines Categorical Focal Loss (Stroke-specific) with MSE of 4 volumes and an Out-of-Interval penalty."""
    alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
    self_gamma = gamma
    self_dim = dim
    self_bce = bce
    self_betha = betha
    self_delta = delta
    num_class = len(alpha)
    self_theta = 1. if theta > 0 else 0.

    fcl_loss = CategoricalFocalLoss(alpha=alpha_tensor, gamma=gamma)

    def cat_focal_loss_wStroke_mse_4vol_ooi(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        N = y_true.shape[0]
        C = y_true.shape[1]
        H = y_true.shape[-2]
        W = y_true.shape[-1]

        focal = fcl_loss(y_pred, y_true)

        # MSE for Volume (Stroke specific, first 4 channels)
        true_wmh_1hot_pt = y_true[:, 0:4, ...]
        pred_wmh_1hot_pt = y_pred[:, 0:4, ...]
        
        y_true_f1hot_wmh = convert_from_1hot_pt(true_wmh_1hot_pt, batch_size=N, num_class=4, height=H, width=W)
        y_pred_f1hot_wmh = convert_from_1hot_pt(pred_wmh_1hot_pt, batch_size=N, num_class=4, height=H, width=W)
        
        mask_true_vol_wmh = (y_true_f1hot_wmh >= 2)
        mask_pred_vol_wmh = (y_pred_f1hot_wmh >= 2)

        vol_real_per_sample = mask_true_vol_wmh.float().sum(dim=tuple(range(1, mask_true_vol_wmh.ndim)))
        vol_pred_per_sample = mask_pred_vol_wmh.float().sum(dim=tuple(range(1, mask_pred_vol_wmh.ndim)))

        vol_real = (vol_real_per_sample / 1000.0) * self_dim
        vol_pred = (vol_pred_per_sample / 1000.0) * self_dim
        
        # Standard MSE of volume (for WMH)
        # mse_vol_standard_wmh = F.mse_loss(vol_pred, vol_real, reduction='mean') # For reference

        # MinVE calculation: selects classes [0,1,3] from pred for volume.
        # `y_pred` here is the *full* prediction tensor, not just WMH channels.
        minve_pred_1hot_pt = y_pred[:, [0,1,3], ...]
        minve_pred_f1hot_pt = convert_from_1hot_pt(minve_pred_1hot_pt, batch_size=N, num_class=3, height=H, width=W)
        
        minve_vol_pred_per_sample = (minve_pred_f1hot_pt == 2).float().sum(dim=tuple(range(1, minve_pred_f1hot_pt.ndim)))
        minve_vol_pred = (minve_vol_pred_per_sample / 1000.0) * self_dim

        # MaxVE calculation: selects classes [0,2,3] from pred for volume
        maxve_pred_1hot_pt = y_pred[:, [0,2,3], ...]
        maxve_pred_f1hot_pt = convert_from_1hot_pt(maxve_pred_1hot_pt, batch_size=N, num_class=3, height=H, width=W)
        
        maxve_vol_pred_per_sample = (maxve_pred_f1hot_pt != 0).float().sum(dim=tuple(range(1, maxve_pred_f1hot_pt.ndim)))
        maxve_vol_pred = (maxve_vol_pred_per_sample / 1000.0) * self_dim

        # IS Out of Interval (OOI) calculation (using vol_real, vol_pred from WMH)
        larger_than_maxve = (vol_real > maxve_vol_pred)
        smaller_than_minve = (vol_real < minve_vol_pred)
        
        out_of_interval_mask = (larger_than_maxve | smaller_than_minve).float()
        out_of_interval_factor = (out_of_interval_mask * self_delta) + self_theta
        
        mse_vol_diff_per_sample = (vol_real - vol_pred)
        mse_vol_ooi = torch.mean( (mse_vol_diff_per_sample * out_of_interval_factor) ** 2 )

        ooi_target = torch.zeros_like(out_of_interval_mask)
        bce_vol_ooi = F.binary_cross_entropy(out_of_interval_mask, ooi_target, reduction='mean')

        return focal + self_betha * mse_vol_ooi.float() + self_bce * bce_vol_ooi.float()

    return cat_focal_loss_wStroke_mse_4vol_ooi