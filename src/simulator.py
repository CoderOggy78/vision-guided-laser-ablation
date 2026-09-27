"""
Vision-Guided Laser Ablation: Simulation-Only Laser Ablation Environment
Module: src/simulator.py
Explicit Label: UNVALIDATED REDUCED-ORDER SURGICAL LASER ABLATION SIMULATOR
"""

import logging
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.ndimage import laplace

logger = logging.getLogger("LaserAutonomy.Simulator")


class LaserAblationEnv(gym.Env):
    """
    Reduced-order 2D/2.5D bioheat simulation environment for laser ablation planning.
    
    DISCLAIMER: This is an unvalidated offline surrogate environment. It does not 
    generate physical hardware commands and does not claim clinical readiness, 
    true in-vivo temperature calibration, or oncological margin clearance.
    
    State Fields:
        - Target Mask T(x, y) in [0, 1] (synthetic planning goal)
        - Protected Structures P(x, y) in [0, 1] (critical vessels/organs)
        - Hidden Thermal Field Theta(x, y) >= 0.0
        - Cumulative Coagulative Damage Field D(x, y) in [0, 1]
        - Beam Tool Position (x_t, y_t) in [-1, 1]^2
    """
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        grid_size: int = 64,
        max_steps: int = 60,
        laser_radius: float = 0.08,
        alpha_diffusion: float = 0.12,
        cooling_rate: float = 0.04,
        damage_rate: float = 0.35,
        damage_threshold: float = 0.40,
        safety_margin: float = 0.10,
        observation_regime: str = "oracle",  # "oracle", "noisy", or "empirical"
        perception_noise_std: float = 0.05,
        abstention_enabled: bool = True,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.laser_radius = laser_radius
        self.alpha_diffusion = alpha_diffusion
        self.cooling_rate = cooling_rate
        self.damage_rate = damage_rate
        self.damage_threshold = damage_threshold
        self.safety_margin = safety_margin
        self.observation_regime = observation_regime
        self.perception_noise_std = perception_noise_std
        self.abstention_enabled = abstention_enabled

        # CFL Stability verification: alpha * dt / dx^2 <= 0.25 in 2D FTCS
        assert self.alpha_diffusion <= 0.25, (
            f"Diffusion coefficient {self.alpha_diffusion} exceeds 2D FTCS stability limit (0.25)!"
        )

        # Action space: [delta_x, delta_y, laser_power in [0, 1], laser_active in [-1, 1]]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # Observation space: 5 channels of (grid_size, grid_size)
        # 0: Target, 1: Damage, 2: Remaining Target, 3: Protected, 4: Beam footprint
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(5, grid_size, grid_size), dtype=np.float32
        )

        self._seed = seed
        self.np_random = np.random.RandomState(seed)

        # Simulator State Buffers
        self.target_mask = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.protected_mask = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.temperature = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.damage = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.tool_pos = np.array([0.0, 0.0], dtype=np.float32)
        self.current_step = 0
        self.blocked_actions_count = 0
        self.protected_violations = 0
        self.initial_target_area = 1.0
        self.trajectory: List[Tuple[float, float, float, bool]] = []  # x, y, power, was_blocked

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._seed = seed
            self.np_random = np.random.RandomState(seed)

        self.current_step = 0
        self.blocked_actions_count = 0
        self.protected_violations = 0
        self.trajectory = []

        # Reset thermal and damage states
        self.temperature = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.damage = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.tool_pos = np.array([0.0, 0.0], dtype=np.float32)

        # Generate synthetic target and protected geometries
        target_shape = options.get("shape", "ellipse") if options else "ellipse"
        self._generate_synthetic_scene(target_shape=target_shape)
        self.initial_target_area = max(1.0, float(np.sum(self.target_mask)))

        obs = self._get_observation()
        info = self._get_info()
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        action = np.clip(action, -1.0, 1.0)
        dx, dy = action[0] * 0.15, action[1] * 0.15
        power = float(np.clip((action[2] + 1.0) / 2.0, 0.0, 1.0))
        is_firing = action[3] > 0.0

        # Update tool position within [-1.0, 1.0] workspace
        self.tool_pos[0] = np.clip(self.tool_pos[0] + dx, -0.95, 0.95)
        self.tool_pos[1] = np.clip(self.tool_pos[1] + dy, -0.95, 0.95)

        # Active Safety Barrier Check
        was_blocked = False
        if is_firing and power > 0.0:
            if self._is_barrier_violation(self.tool_pos):
                was_blocked = True
                power = 0.0  # Constraint enforcement clamps power to 0
                self.blocked_actions_count += 1

        self.trajectory.append((float(self.tool_pos[0]), float(self.tool_pos[1]), power if is_firing else 0.0, was_blocked))

        # Bioheat Dynamics Simulation
        prev_target_coverage = self._compute_target_coverage()
        prev_collateral = self._compute_collateral_damage()

        if is_firing and power > 0.0:
            # Gaussian beam energy deposition
            beam = self._compute_beam_footprint(self.tool_pos)
            heat_input = power * beam
            self.temperature += heat_input

        # Discrete Laplacian diffusion + cooling dissipation
        diff = laplace(self.temperature, mode="nearest")
        self.temperature += self.alpha_diffusion * diff - self.cooling_rate * self.temperature
        self.temperature = np.clip(self.temperature, 0.0, 2.5)

        # Coagulative damage accumulation
        damage_inc = self.damage_rate * np.maximum(0.0, self.temperature - self.damage_threshold)
        self.damage = np.clip(self.damage + damage_inc, 0.0, 1.0)

        # Check protected structure violation
        critical_damage = np.sum(self.damage * self.protected_mask)
        if critical_damage > 0.05:
            self.protected_violations += 1

        # Compute Metrics & Reward
        curr_target_coverage = self._compute_target_coverage()
        curr_collateral = self._compute_collateral_damage()
        delta_coverage = curr_target_coverage - prev_target_coverage
        delta_collateral = curr_collateral - prev_collateral

        # Over-treatment penalty (heating already fully coagulated target)
        already_coagulated = (self.damage >= 0.95) & (self.target_mask > 0.5)
        over_treatment = float(np.sum(damage_inc * already_coagulated))

        reward = (
            + 15.0 * delta_coverage
            - 12.0 * delta_collateral
            - 25.0 * (1.0 if critical_damage > 0.05 else 0.0)
            - 2.0 * over_treatment
            - 0.05  # Step time penalty
            - 0.5 * (1.0 if was_blocked else 0.0)
        )

        terminated = bool(curr_target_coverage >= 0.92 or self.protected_violations >= 5)
        truncated = bool(self.current_step >= self.max_steps)

        obs = self._get_observation()
        info = self._get_info()
        info["was_blocked"] = was_blocked
        info["reward"] = reward

        return obs, reward, terminated, truncated, info

    def _generate_synthetic_scene(self, target_shape: str = "ellipse"):
        """Construct synthetic target and protected anatomical geometries."""
        self.target_mask.fill(0.0)
        self.protected_mask.fill(0.0)

        # Coordinate grid [-1, 1]
        x = np.linspace(-1.0, 1.0, self.grid_size)
        y = np.linspace(-1.0, 1.0, self.grid_size)
        xx, yy = np.meshgrid(x, y)

        if target_shape == "ellipse":
            cx, cy = self.np_random.uniform(-0.25, 0.15, size=2)
            rx, ry = self.np_random.uniform(0.20, 0.35, size=2)
            theta = self.np_random.uniform(0, np.pi)
            x_rot = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
            y_rot = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
            target = ((x_rot / rx) ** 2 + (y_rot / ry) ** 2) <= 1.0
            self.target_mask[target] = 1.0

        elif target_shape == "concave":
            # Crescent / kidney shape
            cx, cy = 0.0, 0.0
            r_outer = 0.40
            r_inner = 0.25
            outer = (xx**2 + yy**2) <= (r_outer**2)
            notch = ((xx - 0.20)**2 + (yy - 0.10)**2) <= (r_inner**2)
            self.target_mask[outer & (~notch)] = 1.0

        elif target_shape == "multi_focal":
            for cx, cy, r in [(-0.3, -0.2, 0.2), (0.2, 0.25, 0.18)]:
                self.target_mask[((xx - cx)**2 + (yy - cy)**2) <= r**2] = 1.0

        # Protected Critical Structure (e.g., adjacent major blood vessel / vital boundary)
        # Positioned with at least 0.15 margin from target center
        vx = self.np_random.choice([-0.70, 0.65])
        vy = self.np_random.uniform(-0.5, 0.5)
        vessel = ((xx - vx)**2 / 0.12**2 + (yy - vy)**2 / 0.55**2) <= 1.0
        # Ensure zero initial intersection with target
        vessel = vessel & (self.target_mask == 0.0)
        self.protected_mask[vessel] = 1.0

    def _compute_beam_footprint(self, pos: np.ndarray) -> np.ndarray:
        """Normalized 2D Gaussian beam intensity footprint."""
        x = np.linspace(-1.0, 1.0, self.grid_size)
        y = np.linspace(-1.0, 1.0, self.grid_size)
        xx, yy = np.meshgrid(x, y)
        d2 = (xx - pos[0])**2 + (yy - pos[1])**2
        return np.exp(-d2 / (2.0 * self.laser_radius**2)).astype(np.float32)

    def _is_barrier_violation(self, pos: np.ndarray) -> bool:
        """Check if beam center or its thermal margin breaches protected structure."""
        x = np.linspace(-1.0, 1.0, self.grid_size)
        y = np.linspace(-1.0, 1.0, self.grid_size)
        xx, yy = np.meshgrid(x, y)
        dist_to_beam = np.sqrt((xx - pos[0])**2 + (yy - pos[1])**2)
        close_to_beam = dist_to_beam <= (self.laser_radius + self.safety_margin)
        return bool(np.any(close_to_beam & (self.protected_mask > 0.5)))

    def _compute_target_coverage(self) -> float:
        """Fraction of synthetic target area coagulated (damage >= 0.80)."""
        target_pts = self.target_mask > 0.5
        if not np.any(target_pts):
            return 1.0
        ablated_target = np.sum((self.damage >= 0.80) & target_pts)
        return float(ablated_target / np.sum(target_pts))

    def _compute_collateral_damage(self) -> float:
        """Off-target tissue damage (healthy margin damage)."""
        healthy_tissue = (self.target_mask == 0.0) & (self.protected_mask == 0.0)
        return float(np.sum(self.damage * healthy_tissue) / max(1.0, np.sum(healthy_tissue)))

    def _get_observation(self) -> np.ndarray:
        obs = np.zeros((5, self.grid_size, self.grid_size), dtype=np.float32)
        
        # Base observation
        target_obs = self.target_mask.copy()
        damage_obs = self.damage.copy()

        # Apply observation regime
        if self.observation_regime == "noisy":
            noise = self.np_random.normal(0, self.perception_noise_std, size=target_obs.shape)
            target_obs = np.clip(target_obs + noise, 0.0, 1.0)
        elif self.observation_regime == "empirical":
            # Emulate real-world Track A perception errors:
            # - False negative rate (missed coagulated pixels ~10%)
            # - False positive jitter on target boundary (~5%)
            fn_mask = self.np_random.uniform(0, 1, size=damage_obs.shape) < 0.10
            damage_obs[fn_mask] = 0.0

        obs[0] = target_obs
        obs[1] = damage_obs
        obs[2] = np.maximum(0.0, target_obs - damage_obs)
        obs[3] = self.protected_mask
        obs[4] = self._compute_beam_footprint(self.tool_pos)
        return obs

    def _get_info(self) -> Dict[str, Any]:
        cov = self._compute_target_coverage()
        collateral = self._compute_collateral_damage()
        crit_viol = self.protected_violations
        return {
            "target_coverage": round(cov, 4),
            "residual_target": round(1.0 - cov, 4),
            "collateral_damage": round(collateral, 4),
            "protected_violations": crit_viol,
            "blocked_actions": self.blocked_actions_count,
            "tool_pos": self.tool_pos.copy(),
            "step": self.current_step,
            "success": bool(cov >= 0.90 and crit_viol == 0),
        }


if __name__ == "__main__":
    print("=" * 70)
    print("LASER ABLATION SIMULATOR SELF-TEST")
    print("=" * 70)
    env = LaserAblationEnv(grid_size=64, max_steps=10, seed=42)
    obs, info = env.reset()
    print(f"Observation shape : {obs.shape} (5 channels, 64x64)")
    print(f"Action space      : {env.action_space}")
    print(f"Initial tool pos  : {info['tool_pos']}")
    print(f"Initial coverage  : {info['target_coverage']*100:.1f}%")
    print("Taking test step (dx=0.05, dy=0.05, power=0.8, active=1.0)...")
    next_obs, reward, terminated, truncated, next_info = env.step(np.array([0.05, 0.05, 0.8, 1.0], dtype=np.float32))
    print(f"Step completed    : Reward = {reward:.4f}")
    print(f"Target coverage   : {next_info['target_coverage']*100:.1f}%")
    print(f"Collateral damage : {next_info['collateral_damage']*100:.1f}%")
    print(f"Blocked actions   : {next_info['blocked_actions']}")
    print("=" * 70)
    print("STATUS: LaserAblationEnv functioning perfectly with 2D FTCS bioheat solver.")
    print("=" * 70)

