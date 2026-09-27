"""
Vision-Guided Laser Ablation: Uncertainty Quantification & Abstention
Module: src/uncertainty.py
"""

import logging
from typing import Dict, Any, List, Tuple
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

logger = logging.getLogger("LaserAutonomy.Uncertainty")


def compute_prediction_uncertainty(scores: np.ndarray) -> np.ndarray:
    """
    Compute uncertainty metrics for predicted detection boxes.
    Uncertainty is inversely proportional to peak detection score / margin.
    """
    if len(scores) == 0:
        return np.array([])
    # Normalized entropy / margin uncertainty: u = 1.0 - confidence
    uncertainty = 1.0 - np.clip(scores, 0.0, 1.0)
    return uncertainty


def evaluate_abstention_policy(
    detections: List[Dict[str, np.ndarray]],
    ground_truths: List[Dict[str, np.ndarray]],
    thresholds: np.ndarray = np.linspace(0.30, 0.90, 15),
    iou_th: float = 0.50,
) -> pd.DataFrame:
    """
    Evaluate uncertainty-aware abstention policy across confidence thresholds.
    Generates Risk-Coverage trade-off data (Research Question 2).
    """
    import pandas as pd
    from src.detector import compute_iou

    results = []
    total_samples = len(detections)

    for th in thresholds:
        retained = 0
        correct_retained = 0
        errors_retained = 0
        abstained = 0

        for det, gt in zip(detections, ground_truths):
            scores = det.get("scores", np.array([]))
            boxes = det.get("boxes", np.array([]))
            gt_boxes = gt.get("boxes", np.array([]))

            # Apply abstention threshold
            keep_mask = scores >= th
            if not np.any(keep_mask) and len(scores) > 0:
                # Abstain on low-confidence detections
                abstained += 1
                continue
            elif len(scores) == 0 and len(gt_boxes) > 0:
                # Model missed detection entirely
                retained += 1
                errors_retained += 1
                continue
            elif len(scores) == 0 and len(gt_boxes) == 0:
                # Correctly negative baseline frame
                retained += 1
                correct_retained += 1
                continue

            retained += 1
            kept_boxes = boxes[keep_mask]
            
            # Check localization accuracy against GT
            has_error = False
            if len(gt_boxes) == 0 and len(kept_boxes) > 0:
                has_error = True  # False positive on negative frame
            elif len(gt_boxes) > 0 and len(kept_boxes) == 0:
                has_error = True  # False negative
            else:
                # Check maximum IoU
                max_iou = 0.0
                for kb in kept_boxes:
                    for gb in gt_boxes:
                        iou = compute_iou(kb, gb)
                        if iou > max_iou:
                            max_iou = iou
                if max_iou < iou_th:
                    has_error = True

            if has_error:
                errors_retained += 1
            else:
                correct_retained += 1

        coverage = retained / max(1, total_samples)
        error_rate = errors_retained / max(1, retained)
        abstention_rate = abstained / max(1, total_samples)

        results.append({
            "confidence_threshold": round(float(th), 3),
            "coverage": round(float(coverage), 4),
            "abstention_rate": round(float(abstention_rate), 4),
            "error_rate": round(float(error_rate), 4),
            "accuracy_retained": round(1.0 - float(error_rate), 4),
        })

    return pd.DataFrame(results)


def apply_synthetic_stress_corruptions(
    image_tensor: torch.Tensor,
    corruption_type: str = "illumination",
    severity: float = 0.5,
) -> torch.Tensor:
    """
    Apply plausible synthetic surgical image corruptions:
    - illumination: light fluctuation / laser plume darkening
    - sensor_noise: CCD/CMOS thermal sensor noise
    - optical_blur: smoke plume / camera motion defocus
    - occlusion: blood splatter or endoscopic lens droplet
    """
    corrupted = image_tensor.clone()
    c, h, w = corrupted.shape

    if corruption_type == "illumination":
        factor = 1.0 - 0.6 * severity
        corrupted = torch.clamp(corrupted * factor, 0.0, 1.0)
    elif corruption_type == "sensor_noise":
        noise = torch.randn_like(corrupted) * (0.15 * severity)
        corrupted = torch.clamp(corrupted + noise, 0.0, 1.0)
    elif corruption_type == "optical_blur":
        np_img = corrupted.permute(1, 2, 0).numpy()
        sigma = 1.0 + 3.0 * severity
        blurred = gaussian_filter(np_img, sigma=(sigma, sigma, 0))
        corrupted = torch.from_numpy(blurred).permute(2, 0, 1).float()
    elif corruption_type == "occlusion":
        occ_size = int(min(h, w) * (0.15 + 0.25 * severity))
        ox = np.random.randint(0, w - occ_size)
        oy = np.random.randint(0, h - occ_size)
        corrupted[:, oy:oy+occ_size, ox:ox+occ_size] = 0.1  # Dark opaque splatter
    return corrupted
