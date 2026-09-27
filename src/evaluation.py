"""
Vision-Guided Laser Ablation: Comprehensive Control Evaluation & Benchmarking
Module: src/evaluation.py
"""

import time
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from src.simulator import LaserAblationEnv
from src.planners import BaseController, RasterScanController, GreedyFeedbackController, ModelPredictiveController
from src.error_bridge import EmpiricalPerceptionErrorModel

logger = logging.getLogger("LaserAutonomy.Evaluation")


def run_single_episode(
    env: LaserAblationEnv,
    controller: BaseController,
    error_model: Optional[EmpiricalPerceptionErrorModel] = None,
    target_shape: str = "ellipse",
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a single matched episode for an ablation controller and log exhaustive metrics."""
    obs, info = env.reset(seed=seed, options={"shape": target_shape})
    controller.reset(obs, info)

    rng = np.random.RandomState(seed + 100)
    step_times = []
    path_length = 0.0
    prev_pos = info["tool_pos"].copy()
    abstention_count = 0
    total_steps = 0

    terminated, truncated = False, False

    while not (terminated or truncated):
        # Apply empirical observation error if enabled
        if error_model is not None:
            noisy_obs, abstained = error_model.corrupt_observation(obs, rng)
            if abstained:
                abstention_count += 1
                # Abstain policy: pause laser, remain stationary
                action = np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32)
            else:
                t0 = time.time()
                action = controller.select_action(noisy_obs, info)
                step_times.append(time.time() - t0)
        else:
            t0 = time.time()
            action = controller.select_action(obs, info)
            step_times.append(time.time() - t0)

        # Environment step
        obs, reward, terminated, truncated, info = env.step(action)
        curr_pos = info["tool_pos"]
        path_length += float(np.linalg.norm(curr_pos - prev_pos))
        prev_pos = curr_pos.copy()
        total_steps += 1

    total_attempts = max(1, total_steps)
    blocked_rate = float(info["blocked_actions"] / total_attempts)
    abstention_rate = float(abstention_count / total_attempts)

    # Over-treatment proxy: total damage on coagulated target tissue
    target_mask = env.target_mask > 0.5
    over_treatment = float(np.sum(np.maximum(0.0, env.damage[target_mask] - 0.90)))

    metrics = {
        "controller": controller.name,
        "target_shape": target_shape,
        "seed": seed,
        "target_coverage_pct": round(info["target_coverage"] * 100, 2),
        "residual_target_pct": round(info["residual_target"] * 100, 2),
        "collateral_damage": round(info["collateral_damage"], 4),
        "protected_violations": int(info["protected_violations"]),
        "over_treatment_proxy": round(over_treatment, 4),
        "path_length": round(path_length, 3),
        "elapsed_steps": int(total_steps),
        "blocked_action_rate_pct": round(blocked_rate * 100, 2),
        "abstention_rate_pct": round(abstention_rate * 100, 2),
        "success": bool(info["success"]),
        "avg_step_latency_ms": round(float(np.mean(step_times) * 1000) if step_times else 0.0, 3),
    }
    return metrics


def benchmark_all_controllers(
    controllers: List[BaseController],
    num_episodes: int = 10,
    shapes: List[str] = ["ellipse", "concave", "multi_focal"],
    observation_regime: str = "oracle",
    error_model: Optional[EmpiricalPerceptionErrorModel] = None,
    seed_base: int = 42,
) -> pd.DataFrame:
    """Benchmark all controllers across unseen geometries, random seeds, and observation regimes."""
    records = []
    env = LaserAblationEnv(grid_size=64, max_steps=60, observation_regime=observation_regime)

    for ctrl in controllers:
        logger.info(f"Evaluating controller: {ctrl.name} (Regime: {observation_regime})...")
        for ep_idx in range(num_episodes):
            shape = shapes[ep_idx % len(shapes)]
            seed = seed_base + ep_idx * 17
            ep_metrics = run_single_episode(
                env=env,
                controller=ctrl,
                error_model=error_model,
                target_shape=shape,
                seed=seed,
            )
            ep_metrics["observation_regime"] = observation_regime
            records.append(ep_metrics)

    df_results = pd.DataFrame(records)
    logger.info(f"Benchmark completed: {len(df_results)} total simulation episodes evaluated.")
    return df_results


def summarize_benchmark_results(df_results: pd.DataFrame) -> pd.DataFrame:
    """Generate aggregate comparison table with mean ± std."""
    agg_funcs = {
        "target_coverage_pct": ["mean", "std"],
        "collateral_damage": ["mean", "std"],
        "protected_violations": ["mean", "sum"],
        "over_treatment_proxy": ["mean", "std"],
        "path_length": ["mean", "std"],
        "elapsed_steps": ["mean"],
        "blocked_action_rate_pct": ["mean"],
        "abstention_rate_pct": ["mean"],
        "success": ["mean"],  # Success rate fraction
        "avg_step_latency_ms": ["mean"],
    }
    summary = df_results.groupby(["controller", "observation_regime"]).agg(agg_funcs)
    return summary
