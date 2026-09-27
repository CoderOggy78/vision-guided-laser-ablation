"""
Vision-Guided Laser Ablation: Supervised Perception Model (Faster R-CNN)
Module: src/detector.py
"""

import os
import time
import logging
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, FasterRCNN_ResNet50_FPN_Weights
import numpy as np

logger = logging.getLogger("LaserAutonomy.Detector")


def build_ablation_detector(
    num_classes: int = 2,
    pretrained_backbone: bool = True,
    backbone_type: str = "resnet50",
    min_size: int = 320,
    max_size: int = 400,
) -> nn.Module:
    """
    Construct a torchvision Faster R-CNN model with custom ROI heads for ablation detection.
    num_classes: 2 (Class 0: background, Class 1: Ablation).
    """
    if backbone_type == "mobilenet":
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights="DEFAULT" if pretrained_backbone else None,
            min_size=min_size,
            max_size=max_size,
        )
    else:
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained_backbone else None
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=weights,
            min_size=min_size,
            max_size=max_size,
        )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    logger.info(f"Ablation detector created ({backbone_type}, in_features={in_features}, classes={num_classes}, min_size={min_size}).")
    return model


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    device: torch.device,
    epoch: int,
    max_norm: float = 5.0,
) -> Dict[str, float]:
    """Train detector for a single epoch with gradient clipping and loss tracking."""
    model.train()
    total_loss = 0.0
    loss_dict_agg = {}

    for i, (images, targets) in enumerate(data_loader):
        images = list(img.to(device) for img in images)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        if not torch.isfinite(losses):
            logger.warning(f"Loss is {losses.item()}, skipping batch.")
            continue

        optimizer.zero_grad()
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        total_loss += losses.item()
        for k, v in loss_dict.items():
            loss_dict_agg[k] = loss_dict_agg.get(k, 0.0) + v.item()

    num_batches = max(1, len(data_loader))
    avg_loss = total_loss / num_batches
    metrics = {k: v / num_batches for k, v in loss_dict_agg.items()}
    metrics["total_loss"] = avg_loss
    return metrics


@torch.no_grad()
def evaluate_detector(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    iou_thresholds: List[float] = [0.50, 0.75],
    conf_thresh: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluate detector on validation/test set.
    Calculates AP50, Precision, Recall, False Positives (on 37C frames), and False Negatives.
    """
    model.eval()
    all_detections = []
    all_ground_truths = []
    num_positive_gt = 0
    num_negative_frames = 0
    false_positives_on_negative_frames = 0
    inference_times = []

    for images, targets in data_loader:
        images_dev = list(img.to(device) for img in images)
        
        t0 = time.time()
        outputs = model(images_dev)
        t_el = (time.time() - t0) / len(images)
        inference_times.append(t_el)

        for out, tgt in zip(outputs, targets):
            pred_boxes = out["boxes"].cpu().numpy()
            pred_scores = out["scores"].cpu().numpy()
            gt_boxes = tgt["boxes"].cpu().numpy()

            # Filter by confidence
            keep = pred_scores >= conf_thresh
            filt_boxes = pred_boxes[keep]
            filt_scores = pred_scores[keep]

            all_detections.append({"boxes": filt_boxes, "scores": filt_scores})
            all_ground_truths.append({"boxes": gt_boxes})

            if len(gt_boxes) == 0:
                num_negative_frames += 1
                if len(filt_boxes) > 0:
                    false_positives_on_negative_frames += 1
            else:
                num_positive_gt += len(gt_boxes)

    # Compute AP50 and AP75
    ap_results = {}
    for iou_th in iou_thresholds:
        ap, p, r = compute_ap(all_detections, all_ground_truths, iou_threshold=iou_th)
        ap_results[f"AP_{int(iou_th*100)}"] = ap
        ap_results[f"Precision_{int(iou_th*100)}"] = p
        ap_results[f"Recall_{int(iou_th*100)}"] = r

    ap_results["fp_on_negative_frames"] = false_positives_on_negative_frames
    ap_results["fp_rate_on_negatives"] = (
        round(false_positives_on_negative_frames / max(1, num_negative_frames), 4)
    )
    ap_results["avg_latency_ms"] = round(np.mean(inference_times) * 1000, 2)
    return ap_results


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calculate Intersection over Union (IoU) of two [x1, y1, x2, y2] bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap(detections, ground_truths, iou_threshold: float = 0.50):
    """Compute Average Precision at specified IoU threshold."""
    true_positives = 0
    false_positives = 0
    total_gts = sum(len(gt["boxes"]) for gt in ground_truths)

    for det, gt in zip(detections, ground_truths):
        pred_b = det["boxes"]
        gt_b = gt["boxes"]
        matched_gt = set()

        for pb in pred_b:
            match_found = False
            best_iou = 0.0
            best_idx = -1
            for g_idx, gb in enumerate(gt_b):
                if g_idx in matched_gt:
                    continue
                iou = compute_iou(pb, gb)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = g_idx
            if best_idx >= 0:
                true_positives += 1
                matched_gt.add(best_idx)
            else:
                false_positives += 1

    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, total_gts)
    # Simple AP estimate
    ap = precision * recall
    return round(ap, 4), round(precision, 4), round(recall, 4)
