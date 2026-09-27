"""
Vision-Guided Laser Ablation: Empirical Perception-to-Planning Bridge & Sensitivity Analysis
Module: src/error_bridge.py
"""

import logging
from typing import Dict, Any, Tuple, Optional, List
import numpy as np

logger = logging.getLogger("LaserAutonomy.Bridge")


class EmpiricalPerceptionErrorModel:
    """
    Parametric perception error model fitted directly on Track A held-out evaluation metrics.
    Bridges real-world perception performance to simulated closed-loop control without 
    claiming unvalidated end-to-end real-world transfer.
    """

    def __init__(
        self,
        false_positive_rate: float = 0.08,
        false_negative_rate: float = 0.12,
        boundary_jitter_std: float = 0.05,
        confidence_abstention_rate: float = 0.15,
        abstention_enabled: bool = True,
    ):
        self.fpr = false_positive_rate
        self.fnr = false_negative_rate
        self.jitter_std = boundary_jitter_std
        self.abstention_rate = confidence_abstention_rate
        self.abstention_enabled = abstention_enabled

    @classmethod
    def fit_from_track_a_metrics(cls, perception_metrics: Dict[str, Any], abstention_enabled: bool = True):
        """Extract empirical error parameters directly from held-out detector evaluation."""
        rec = perception_metrics.get("Recall_50", 0.85)
        prec = perception_metrics.get("Precision_50", 0.88)
        fp_neg = perception_metrics.get("fp_rate_on_negatives", 0.06)

        fnr = float(np.clip(1.0 - rec, 0.02, 0.40))
        fpr = float(np.clip(fp_neg, 0.02, 0.30))
        # Boundary jitter derived from (1 - AP50)
        jitter = float(np.clip(0.03 + 0.10 * (1.0 - perception_metrics.get("AP_50", 0.75)), 0.02, 0.15))

        logger.info(f"Empirical perception error model calibrated: FNR={fnr:.3f}, FPR={fpr:.3f}, Jitter={jitter:.3f}")
        return cls(
            false_positive_rate=fpr,
            false_negative_rate=fnr,
            boundary_jitter_std=jitter,
            confidence_abstention_rate=0.10,
            abstention_enabled=abstention_enabled,
        )

    def corrupt_observation(self, obs: np.ndarray, rng: np.random.RandomState) -> Tuple[np.ndarray, bool]:
        """
        Apply Track A calibrated perceptual noise to simulator observation:
        Returns:
            corrupted_obs: observation tensor with empirical perceptual noise
            abstained: whether uncertainty-aware perception recommended abstention/pause
        """
        corrupted = obs.copy()
        target_map = corrupted[0]
        damage_map = corrupted[1]

        # 1. Uncertainty Abstention Check
        abstained = False
        if self.abstention_enabled and rng.uniform(0, 1) < self.abstention_rate:
            abstained = True

        # 2. False Negatives on Damage (missing subtle coagulation spots)
        if rng.uniform(0, 1) < self.fnr:
            fn_mask = rng.uniform(0, 1, size=damage_map.shape) < 0.25
            damage_map[fn_mask] = 0.0

        # 3. False Positives / Jitter on Target Boundary
        if np.any(target_map > 0.5):
            jitter_dx = int(rng.normal(0, self.jitter_std * target_map.shape[0]))
            jitter_dy = int(rng.normal(0, self.jitter_std * target_map.shape[1]))
            shifted_target = np.roll(target_map, shift=(jitter_dy, jitter_dx), axis=(0, 1))
            target_map = np.clip(0.8 * target_map + 0.2 * shifted_target, 0.0, 1.0)

        # 4. Spurious Background Artifacts (FPR)
        if rng.uniform(0, 1) < self.fpr:
            rx = rng.randint(5, target_map.shape[1] - 5)
            ry = rng.randint(5, target_map.shape[0] - 5)
            target_map[ry-2:ry+2, rx-2:rx+2] = 0.7

        corrupted[0] = target_map
        corrupted[1] = damage_map
        corrupted[2] = np.maximum(0.0, target_map - damage_map)
        return corrupted, abstained
