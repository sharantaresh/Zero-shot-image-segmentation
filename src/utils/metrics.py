import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import precision_score, recall_score

def dice_score(pred, target, smooth=1e-7):
    """Calculate Dice score"""
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def iou_score(pred, target, smooth=1e-7):
    """Calculate IoU score"""
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)

def calculate_precision(pred, target):
    """Calculate precision"""
    pred = (pred > 0.5).float()
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    return precision_score(target, pred, zero_division=1)

def calculate_recall(pred, target):
    """Calculate recall"""
    pred = (pred > 0.5).float()
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    return recall_score(target, pred, zero_division=1)

def calculate_metrics(pred, target):
    """Calculate all metrics"""
    return {
        'dice': dice_score(pred, target).item(),
        'iou': iou_score(pred, target).item(),
        'precision': calculate_precision(pred, target),
        'recall': calculate_recall(pred, target)
    }
