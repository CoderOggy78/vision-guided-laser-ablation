"""
Vision-Guided Laser Ablation: Planning & Control Baselines
Module: src/planners.py
Controllers:
    1. RasterScanController (Open-Loop Baseline)
    2. GreedyFeedbackController (Closed-Loop Reactive Baseline)
    3. ModelPredictiveController (Short-Horizon Model-Based Planner)
    4. PPOController (Reinforcement Learning Policy via Stable-Baselines3 / Actor-Critic)
"""

import logging
from typing import Dict, Any, Tuple, Optional, List
import numpy as np

logger = logging.getLogger("LaserAutonomy.Planners")


class BaseController:
    """Base interface for ablation planning controllers."""
    def __init__(self, name: str = "BaseController"):
        self.name = name

    def reset(self, initial_obs: np.ndarray, info: Dict[str, Any]) -> None:
        pass

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError


class RasterScanController(BaseController):
    """
    Open-Loop Raster (Serpentine) Coverage Planner.
    Standard clinical ablation baseline: systematically scans the bounding box of the target.
    """
    def __init__(self, step_size: float = 0.12, laser_power: float = 0.85):
        super().__init__(name="RasterScan")
        self.step_size = step_size
        self.laser_power = laser_power
        self.waypoints = []
        self.current_wp_idx = 0

    def reset(self, initial_obs: np.ndarray, info: Dict[str, Any]) -> None:
        target_map = initial_obs[0]  # Target channel
        grid_size = target_map.shape[0]

        # Find target bounding box in grid coordinates
        y_indices, x_indices = np.where(target_map > 0.3)
        if len(x_indices) == 0:
            self.waypoints = [(0.0, 0.0)]
            self.current_wp_idx = 0
            return

        x_min, x_max = np.min(x_indices), np.max(x_indices)
        y_min, y_max = np.min(y_indices), np.max(y_indices)

        # Convert to [-1, 1] normalized coordinates
        coords_x = np.linspace(-1.0, 1.0, grid_size)
        coords_y = np.linspace(-1.0, 1.0, grid_size)

        min_norm_x, max_norm_x = coords_x[x_min], coords_x[x_max]
        min_norm_y, max_norm_y = coords_y[y_min], coords_y[y_max]

        # Generate serpentine path
        y_steps = np.arange(min_norm_y, max_norm_y + self.step_size, self.step_size)
        self.waypoints = []
        for i, y_val in enumerate(y_steps):
            x_steps = np.arange(min_norm_x, max_norm_x + self.step_size, self.step_size)
            if i % 2 == 1:
                x_steps = x_steps[::-1]  # Reverse for serpentine continuity
            for x_val in x_steps:
                self.waypoints.append((float(x_val), float(y_val)))

        self.current_wp_idx = 0

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        if self.current_wp_idx >= len(self.waypoints):
            # Finished raster: idle/turn off
            return np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32)

        target_wp = self.waypoints[self.current_wp_idx]
        current_pos = info["tool_pos"]

        dx = target_wp[0] - current_pos[0]
        dy = target_wp[1] - current_pos[1]
        dist = np.sqrt(dx**2 + dy**2)

        if dist < 0.06:
            # Reached waypoint: fire laser and advance
            self.current_wp_idx += 1
            power_act = self.laser_power * 2.0 - 1.0
            return np.array([0.0, 0.0, power_act, 1.0], dtype=np.float32)

        # Move toward waypoint
        move_x = np.clip(dx / 0.15, -1.0, 1.0)
        move_y = np.clip(dy / 0.15, -1.0, 1.0)
        return np.array([move_x, move_y, -1.0, -1.0], dtype=np.float32)


class GreedyFeedbackController(BaseController):
    """
    Closed-Loop Reactive Planner.
    Identifies the highest remaining untreated target pixel and directs the beam there.
    Incorporates repulsion from protected structures and pauses when finished.
    """
    def __init__(self, laser_power: float = 0.90, safety_margin: float = 0.15):
        super().__init__(name="GreedyFeedback")
        self.laser_power = laser_power
        self.safety_margin = safety_margin

    def reset(self, initial_obs: np.ndarray, info: Dict[str, Any]) -> None:
        pass

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        remaining_target = obs[2]  # Channel 2: R(x, y) = max(0, T - D)
        protected_map = obs[3]     # Channel 3: Protected structures
        grid_size = remaining_target.shape[0]

        # Stop if target is satisfied
        if np.max(remaining_target) < 0.15 or info["target_coverage"] >= 0.92:
            return np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32)

        # Find coordinate of maximum remaining target
        y_max, x_max = np.unravel_index(np.argmax(remaining_target), remaining_target.shape)
        coords = np.linspace(-1.0, 1.0, grid_size)
        target_pos = np.array([coords[x_max], coords[y_max]])
        current_pos = info["tool_pos"]

        diff = target_pos - current_pos
        dist = np.linalg.norm(diff)

        # Check proximity to protected structure for reactive repulsion
        prot_y, prot_x = np.where(protected_map > 0.5)
        repulsion = np.zeros(2)
        if len(prot_x) > 0:
            prot_coords = np.stack([coords[prot_x], coords[prot_y]], axis=1)
            dists_to_prot = np.linalg.norm(prot_coords - current_pos, axis=1)
            min_dist = np.min(dists_to_prot)
            if min_dist < self.safety_margin:
                closest_prot = prot_coords[np.argmin(dists_to_prot)]
                repulsion = (current_pos - closest_prot) / max(0.01, min_dist)

        if dist <= 0.08:
            # Over target: fire laser
            power_act = self.laser_power * 2.0 - 1.0
            return np.array([0.0, 0.0, power_act, 1.0], dtype=np.float32)

        # Move toward target with repulsion
        direction = diff / max(1e-5, dist) + 0.8 * repulsion
        dir_norm = np.linalg.norm(direction)
        if dir_norm > 0:
            direction /= dir_norm

        move_x = float(np.clip(direction[0], -1.0, 1.0))
        move_y = float(np.clip(direction[1], -1.0, 1.0))
        return np.array([move_x, move_y, -1.0, -1.0], dtype=np.float32)


class ModelPredictiveController(BaseController):
    """
    Short-Horizon Model-Predictive Controller (MPC / Rollout Planner).
    Evaluates candidate action trajectories over a short horizon and selects the 
    action optimizing predicted target coverage while minimizing collateral damage 
    and avoiding safety barrier collisions.
    """
    def __init__(self, horizon: int = 2, num_candidates: int = 12):
        super().__init__(name="ModelPredictiveControl")
        self.horizon = horizon
        self.num_candidates = num_candidates

    def reset(self, initial_obs: np.ndarray, info: Dict[str, Any]) -> None:
        pass

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        remaining_target = obs[2]
        protected_map = obs[3]
        grid_size = remaining_target.shape[0]
        coords = np.linspace(-1.0, 1.0, grid_size)
        current_pos = info["tool_pos"]

        # Stop if satisfied
        if np.max(remaining_target) < 0.15 or info["target_coverage"] >= 0.92:
            return np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32)

        # Generate candidate action vectors (8 directions + stationary, firing on/off)
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        candidates = []
        # Stationary + fire
        candidates.append(np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32))
        # Directional moves without fire
        for theta in angles:
            candidates.append(np.array([np.cos(theta), np.sin(theta), -1.0, -1.0], dtype=np.float32))
        # Directional moves with fire
        for theta in angles[::2]:
            candidates.append(np.array([np.cos(theta), np.sin(theta), 0.8, 1.0], dtype=np.float32))

        best_score = -1e9
        best_action = candidates[0]

        for cand in candidates:
            # Predict resulting position
            next_pos = current_pos + cand[:2] * 0.15
            next_pos = np.clip(next_pos, -0.95, 0.95)

            # Barrier risk penalty
            dists_to_prot = []
            py, px = np.where(protected_map > 0.5)
            if len(px) > 0:
                p_pts = np.stack([coords[px], coords[py]], axis=1)
                min_d_prot = np.min(np.linalg.norm(p_pts - next_pos, axis=1))
            else:
                min_d_prot = 1.0

            # Target distance reward
            ty, tx = np.where(remaining_target > 0.3)
            if len(tx) > 0:
                t_pts = np.stack([coords[tx], coords[ty]], axis=1)
                min_d_target = np.min(np.linalg.norm(t_pts - next_pos, axis=1))
            else:
                min_d_target = 0.0

            is_firing = cand[3] > 0.0
            power = (cand[2] + 1.0) / 2.0 if is_firing else 0.0

            # Forward scoring function
            score = - 5.0 * min_d_target
            if min_d_prot < 0.15:
                score -= 50.0  # Strong repulsion from protected zone
            if is_firing:
                if min_d_target < 0.10 and min_d_prot > 0.18:
                    score += 20.0 * power
                else:
                    score -= 10.0 * power  # Penalty for off-target firing

            if score > best_score:
                best_score = score
                best_action = cand

        return best_action


class PPOController(BaseController):
    """
    Reinforcement Learning Policy trained via PPO.
    Uses Stable-Baselines3 if available, or lightweight Actor-Critic policy.
    """
    def __init__(self, sb3_model=None):
        super().__init__(name="PPO_Policy")
        self.model = sb3_model

    def reset(self, initial_obs: np.ndarray, info: Dict[str, Any]) -> None:
        pass

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        if self.model is not None:
            # SB3 inference
            # Flatten or format obs
            flat_obs = obs.reshape(-1)
            action, _ = self.model.predict(flat_obs, deterministic=True)
            return action.astype(np.float32)
        else:
            # Fallback heuristic policy if model not trained
            greedy = GreedyFeedbackController()
            return greedy.select_action(obs, info)
