import os
import matplotlib.pyplot as plt
import torch
import numpy as np
import random
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, auc, precision_recall_curve

def set_seed(seed):
    """Set global random seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def get_metrics(real_score, predict_score):
    """Calculate evaluation metrics with improved stability."""
    # Handle potential nan values
    if np.isnan(predict_score).any() or np.isnan(real_score).any():
        print("⚠️ Warning: NaN values detected in predictions, replacing with 0.5")
        predict_score = np.nan_to_num(predict_score, nan=0.5)
        real_score = np.nan_to_num(real_score, nan=0)

    # Ensure predictions are in valid range
    predict_score = np.clip(predict_score, 0.0, 1.0)

    # Calculate AUC
    try:
        if len(np.unique(real_score)) < 2:
            print("⚠️ Warning: Only one class present in real_score, setting AUC to 0.5")
            AUC = 0.5
        else:
            AUC = roc_auc_score(real_score, predict_score)
    except Exception as e:
        print(f"⚠️ AUC calculation failed: {e}, setting to 0.5")
        AUC = 0.5

    # Calculate AUPR
    try:
        if len(np.unique(real_score)) < 2:
            print("⚠️ Warning: Only one class present in real_score, setting AUPR to 0.5")
            AUPR = 0.5
        else:
            AUPR = average_precision_score(real_score, predict_score)
    except Exception as e:
        print(f"⚠️ AUPR calculation failed: {e}, setting to 0.5")
        AUPR = 0.5

    # Binary predictions
    predict_binary = (predict_score >= 0.5).astype(int)

    # Calculate confusion matrix elements
    TP = np.sum((real_score == 1) & (predict_binary == 1))
    TN = np.sum((real_score == 0) & (predict_binary == 0))
    FP = np.sum((real_score == 0) & (predict_binary == 1))
    FN = np.sum((real_score == 1) & (predict_binary == 0))

    # Calculate metrics with zero-division protection
    total = TP + TN + FP + FN
    Acc = (TP + TN) / total if total > 0 else 0

    Sen = TP / (TP + FN) if (TP + FN) > 0 else 0
    Spec = TN / (TN + FP) if (TN + FP) > 0 else 0
    Prec = TP / (TP + FP) if (TP + FP) > 0 else 0
    F1 = 2 * Prec * Sen / (Prec + Sen) if (Prec + Sen) > 0 else 0

    return AUC, AUPR, Acc, F1, Prec, Sen, Spec

def get_metrics_auc(real_score, predict_score):
    """Calculate AUC and AUPR metrics with improved error handling."""
    # Handle potential nan values
    if np.isnan(predict_score).any() or np.isnan(real_score).any():
        predict_score = np.nan_to_num(predict_score, nan=0.5)
        real_score = np.nan_to_num(real_score, nan=0)

    # Ensure predictions are in valid range
    predict_score = np.clip(predict_score, 0.0, 1.0)

    try:
        if len(np.unique(real_score)) < 2:
            AUC = 0.5
        else:
            AUC = roc_auc_score(real_score, predict_score)
    except Exception as e:
        print(f"⚠️ AUC calculation error: {e}")
        AUC = 0.5

    try:
        if len(np.unique(real_score)) < 2:
            AUPR = 0.5
        else:
            AUPR = average_precision_score(real_score, predict_score)
    except Exception as e:
        print(f"⚠️ AUPR calculation error: {e}")
        AUPR = 0.5

    return AUC, AUPR

def plot_result_auc(args, real_score, predict_score, AUC):
    """Plot ROC curve."""
    try:
        fpr, tpr, _ = roc_curve(real_score, predict_score)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        lw = 2
        plt.plot(fpr, tpr, color='darkorange', lw=lw, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(args.saved_path, 'roc_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ ROC curve saved to {args.saved_path}/roc_curve.png")
    except Exception as e:
        print(f"❌ Failed to plot ROC curve: {e}")

def plot_result_aupr(args, real_score, predict_score, AUPR):
    """Plot Precision-Recall curve."""
    try:
        precision, recall, _ = precision_recall_curve(real_score, predict_score)

        plt.figure(figsize=(8, 6))
        lw = 2
        plt.plot(recall, precision, color='darkorange', lw=lw, label=f'PR curve (AUPR = {AUPR:.4f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(args.saved_path, 'pr_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ PR curve saved to {args.saved_path}/pr_curve.png")
    except Exception as e:
        print(f"❌ Failed to plot PR curve: {e}")


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance."""

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Ensure inputs are in a reasonable range to prevent numerical issues
        inputs = torch.clamp(inputs, min=-10, max=10)

        # Calculate BCE loss
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')

        # Calculate p_t
        pt = torch.exp(-BCE_loss)

        # Calculate focal weight
        focal_weight = self.alpha * (1 - pt) ** self.gamma

        # Calculate focal loss
        focal_loss = focal_weight * BCE_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class BalancedBCELoss(nn.Module):
    """Balanced BCE Loss that automatically calculates class weights."""

    def __init__(self, reduction='mean'):
        super(BalancedBCELoss, self).__init__()
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Ensure inputs are in a reasonable range
        inputs = torch.clamp(inputs, min=-10, max=10)

        # Calculate class weights dynamically
        num_pos = targets.sum().float()
        num_neg = (targets.numel() - num_pos).float()

        # Avoid division by zero
        if num_pos == 0:
            pos_weight = torch.tensor(1.0, device=targets.device)
        else:
            pos_weight = num_neg / num_pos

        # Clamp weights to reasonable range
        pos_weight = torch.clamp(pos_weight, min=0.1, max=10.0)

        # Calculate weighted BCE loss
        loss = F.binary_cross_entropy_with_logits(
            inputs, targets,
            pos_weight=pos_weight,
            reduction=self.reduction
        )

        return loss

class AdaptiveFocalLoss(nn.Module):
    """Adaptive Focal Loss that adjusts alpha based on class distribution."""

    def __init__(self, gamma=2.0, reduction='mean'):
        super(AdaptiveFocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Ensure inputs are in a reasonable range
        inputs = torch.clamp(inputs, min=-10, max=10)

        # Calculate dynamic alpha based on batch class distribution
        pos_ratio = targets.sum() / targets.numel()
        neg_ratio = 1 - pos_ratio

        # Avoid extreme cases
        pos_ratio = torch.clamp(pos_ratio, min=0.01, max=0.99)
        neg_ratio = torch.clamp(neg_ratio, min=0.01, max=0.99)

        # Assign higher weight to minority class
        alpha_pos = neg_ratio  # Weight for positive samples = negative ratio
        alpha_neg = pos_ratio  # Weight for negative samples = positive ratio

        # Calculate BCE loss
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')

        # Calculate p_t
        pt = torch.exp(-BCE_loss)

        # Dynamic alpha
        alpha = torch.where(targets == 1, alpha_pos, alpha_neg)

        # Calculate focal loss
        focal_loss = alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class StableBCELoss(nn.Module):
    """Stable BCE Loss with numerical stability improvements."""

    def __init__(self, reduction='mean', pos_weight=None):
        super(StableBCELoss, self).__init__()
        self.reduction = reduction
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        # Ensure inputs are in a reasonable range
        inputs = torch.clamp(inputs, min=-10, max=10)

        # Use standard BCE loss with optional pos_weight
        if self.pos_weight is not None:
            loss = F.binary_cross_entropy_with_logits(
                inputs, targets,
                pos_weight=self.pos_weight,
                reduction=self.reduction
            )
        else:
            loss = F.binary_cross_entropy_with_logits(
                inputs, targets,
                reduction=self.reduction
            )

        return loss
