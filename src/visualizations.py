"""
Vision-Guided Laser Ablation: Integrated Visualizations & Animation
Module: src/visualizations.py
"""

import os
import logging
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from PIL import Image

logger = logging.getLogger("LaserAutonomy.Vis")

# Set publication style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 10


def plot_dataset_overview_gallery(meta_df: pd.DataFrame, output_path: str) -> str:
    """Plot representative images across organs and temperatures with bounding box overlays."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Track A — Real-Data Experimental Dataset Overview (Danilov et al. 2024)", fontsize=13, weight="bold")

    samples = meta_df.drop_duplicates(subset=["body_part", "temperature"]).head(8)
    for idx, (_, row) in enumerate(samples.iterrows()):
        ax = axes[idx // 4, idx % 4]
        img_path = row["img_path"]
        if os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
            # Overlay box if present
            if not np.isnan(row.get("x1", np.nan)):
                x1, y1, bw, bh = row["x1"], row["y1"], row["box_width"], row["box_height"]
                rect = patches.Rectangle((x1, y1), bw, bh, linewidth=2, edgecolor="#FF3B30", facecolor="none")
                ax.add_patch(rect)
                ax.text(x1, y1 - 8, f"Ablation ({row['temperature']}°C)", color="#FF3B30", fontsize=9, weight="bold", backgroundcolor="#FFFFFFB0")
        else:
            ax.text(0.5, 0.5, "Image File", ha="center", va="center")

        organ = row.get("body_part", "Organ").capitalize()
        temp = row.get("temperature", "37")
        ax.set_title(f"{organ} @ {temp}°C", fontsize=10, weight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Dataset overview saved: {output_path}")
    return output_path


def plot_data_leakage_comparison(meta_df: pd.DataFrame, output_path: str) -> str:
    """Visualize study overlap in Author Split vs zero overlap in Leakage-Resistant Split."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Data Leakage Audit: Author Split vs Leakage-Resistant Group Split", fontsize=12, weight="bold")

    # Author Split study cross-tabulation
    ct_author = pd.crosstab(meta_df["study"], meta_df["split"]).head(10)
    ct_author.plot(kind="barh", stacked=True, ax=ax1, color=["#FF9500", "#007AFF"], alpha=0.85)
    ax1.set_title("Author Split (Danilov et al. 2024)\n[Images from Same Studies in Both Train & Test]", fontsize=10)
    ax1.set_xlabel("Number of Images")
    ax1.set_ylabel("Study ID")

    # Leakage-resistant split
    split_col = "leakage_free_split" if "leakage_free_split" in meta_df.columns else "split"
    ct_free = pd.crosstab(meta_df["study"], meta_df[split_col]).head(10)
    ct_free.plot(kind="barh", stacked=True, ax=ax2, color=["#34C759", "#5856D6"], alpha=0.85)
    ax2.set_title("Leakage-Resistant Group Split (This Work)\n[Entire Studies Strictly Partitioned]", fontsize=10)
    ax2.set_xlabel("Number of Images")
    ax2.set_ylabel("")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Data leakage plot saved: {output_path}")
    return output_path


def plot_training_curves(train_losses: List[float], val_ap50: List[float], output_path: str) -> str:
    """Plot detector training loss and validation AP50 progression."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, "o-", color="#007AFF", linewidth=2, label="Faster R-CNN Loss")
    ax1.set_title("Supervised Training Loss", fontsize=11, weight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Total Loss")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    epochs_val = range(1, len(val_ap50) + 1)
    ax2.plot(epochs_val, val_ap50, "s-", color="#34C759", linewidth=2, label="Validation AP@50")
    ax2.set_title("Detection Localization Performance (AP@50)", fontsize=11, weight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("AP@50")
    ax2.set_ylim(0.0, 1.05)
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Training curves saved: {output_path}")
    return output_path


def plot_ground_truth_vs_predicted(
    img_tensor: np.ndarray,
    gt_boxes: List[List[float]],
    pred_boxes: List[List[float]],
    pred_scores: List[float],
    output_path: str,
) -> str:
    """Plot side-by-side ground truth vs predicted bounding boxes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Display image
    if img_tensor.shape[0] == 3:
        disp_img = np.transpose(img_tensor, (1, 2, 0))
    else:
        disp_img = img_tensor

    ax1.imshow(disp_img)
    ax1.set_title("Ground-Truth Annotation", fontsize=11, weight="bold")
    for box in gt_boxes:
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="#34C759", facecolor="none")
        ax1.add_patch(rect)
        ax1.text(x1, y1 - 6, "GT Ablation", color="#34C759", fontsize=9, weight="bold")
    ax1.axis("off")

    ax2.imshow(disp_img)
    ax2.set_title("Faster R-CNN Detection", fontsize=11, weight="bold")
    for box, score in zip(pred_boxes, pred_scores):
        if score < 0.40:
            continue
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="#FF3B30", facecolor="none")
        ax2.add_patch(rect)
        ax2.text(x1, y1 - 6, f"Pred ({score:.2f})", color="#FF3B30", fontsize=9, weight="bold", backgroundcolor="#FFFFFFB0")
    ax2.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"GT vs Predicted plot saved: {output_path}")
    return output_path


def plot_risk_coverage_curve(abstention_df: pd.DataFrame, output_path: str) -> str:
    """Plot Risk vs Coverage curve illustrating benefits of uncertainty-aware abstention."""
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        abstention_df["coverage"] * 100,
        abstention_df["error_rate"] * 100,
        "o-",
        color="#AF52DE",
        linewidth=2.2,
        markersize=6,
        label="Empirical Risk-Coverage Trade-off",
    )
    ax.set_title("Research Question 2: Error Reduction vs Retained Coverage", fontsize=11, weight="bold")
    ax.set_xlabel("Retained Perception Coverage (%) [Lower = Higher Abstention]")
    ax.set_ylabel("Localization Error Rate (%)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Risk-coverage curve saved: {output_path}")
    return output_path


def plot_simulator_environment_state(env, output_path: str) -> str:
    """Plot 4-panel view of simulator state: Target, Protected, Thermal, Damage."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Track B — Unvalidated Reduced-Order Surgical Laser Ablation Simulator", fontsize=12, weight="bold")

    axes[0].imshow(env.target_mask, cmap="Reds", vmin=0, vmax=1)
    axes[0].set_title("Synthetic Target Mask T(x, y)")
    axes[0].axis("off")

    axes[1].imshow(env.protected_mask, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Protected Critical Structure P(x, y)")
    axes[1].axis("off")

    axes[2].imshow(env.temperature, cmap="inferno", vmin=0, vmax=2.0)
    axes[2].set_title("Thermal Field Theta(x, y)")
    axes[2].axis("off")

    axes[3].imshow(env.damage, cmap="magma", vmin=0, vmax=1.0)
    axes[3].set_title("Cumulative Damage Field D(x, y)")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Simulator state plot saved: {output_path}")
    return output_path


def plot_controller_trajectories_overlay(
    controllers: List[Any],
    env,
    output_path: str,
    target_shape: str = "ellipse",
) -> str:
    """Plot planned and executed beam trajectories for all controllers on identical scene."""
    fig, axes = plt.subplots(1, len(controllers), figsize=(4.5 * len(controllers), 4.5))
    if len(controllers) == 1:
        axes = [axes]

    fig.suptitle(f"Track B — Controller Trajectories & Safety Barriers (Target: {target_shape.capitalize()})", fontsize=12, weight="bold")

    for idx, ctrl in enumerate(controllers):
        ax = axes[idx]
        obs, info = env.reset(seed=42, options={"shape": target_shape})
        ctrl.reset(obs, info)

        # Run episode and capture trajectory
        traj = []
        terminated, truncated = False, False
        while not (terminated or truncated):
            action = ctrl.select_action(obs, info)
            obs, r, terminated, truncated, info = env.step(action)
            traj.append(info["tool_pos"].copy())

        # Render background scene
        scene = np.zeros((env.grid_size, env.grid_size, 3), dtype=np.float32)
        scene[:, :, 0] += env.target_mask * 0.7       # Red target
        scene[:, :, 2] += env.protected_mask * 0.8    # Blue protected structure
        scene[:, :, 1] += env.damage * 0.6            # Greenish coagulated tissue
        scene = np.clip(scene, 0.0, 1.0)

        ax.imshow(scene, extent=[-1, 1, -1, 1], origin="lower")

        # Plot trajectory line
        traj_arr = np.array(traj)
        if len(traj_arr) > 1:
            ax.plot(traj_arr[:, 0], traj_arr[:, 1], "w-", linewidth=1.5, alpha=0.85, label="Beam Path")
            ax.plot(traj_arr[0, 0], traj_arr[0, 1], "go", markersize=6, label="Start")
            ax.plot(traj_arr[-1, 0], traj_arr[-1, 1], "rx", markersize=7, label="End")

        cov = info["target_coverage"] * 100
        collateral = info["collateral_damage"]
        blocked = info["blocked_actions"]
        ax.set_title(f"{ctrl.name}\nCov: {cov:.1f}% | Off-Target: {collateral:.3f}\nBlocked Firing: {blocked}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Trajectories overlay saved: {output_path}")
    return output_path


def plot_benchmark_comparisons(df_benchmark: pd.DataFrame, output_path: str) -> str:
    """Plot comparative bar charts across all controllers and metrics."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    fig.suptitle("Track B — Controller Performance Benchmarks Across Unseen Geometries", fontsize=12, weight="bold")

    summary = df_benchmark.groupby("controller").agg({
        "target_coverage_pct": "mean",
        "collateral_damage": "mean",
        "path_length": "mean",
        "success": "mean",
    }).reset_index()

    colors = ["#007AFF", "#34C759", "#FF9500", "#AF52DE"]

    # Target Coverage
    axes[0].bar(summary["controller"], summary["target_coverage_pct"], color=colors, alpha=0.85)
    axes[0].set_title("Target Coverage (%) [Higher is Better]", fontsize=10, weight="bold")
    axes[0].set_ylabel("Coverage (%)")
    axes[0].set_ylim(0, 105)
    axes[0].tick_params(axis="x", rotation=25)

    # Collateral Damage
    axes[1].bar(summary["controller"], summary["collateral_damage"], color=colors, alpha=0.85)
    axes[1].set_title("Off-Target Collateral Damage [Lower is Better]", fontsize=10, weight="bold")
    axes[1].set_ylabel("Collateral Damage Proxy")
    axes[1].tick_params(axis="x", rotation=25)

    # Path Length
    axes[2].bar(summary["controller"], summary["path_length"], color=colors, alpha=0.85)
    axes[2].set_title("Path Length / Motion Economy [Lower is Better]", fontsize=10, weight="bold")
    axes[2].set_ylabel("Normalized Distance")
    axes[2].tick_params(axis="x", rotation=25)

    # Success Rate
    axes[3].bar(summary["controller"], summary["success"] * 100, color=colors, alpha=0.85)
    axes[3].set_title("Task Success Rate (%) [Cov >= 90% & Zero Violations]", fontsize=10, weight="bold")
    axes[3].set_ylabel("Success Rate (%)")
    axes[3].set_ylim(0, 105)
    axes[3].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Benchmark comparison plot saved: {output_path}")
    return output_path


def create_simulation_animation_gif(
    env,
    controller,
    output_path: str,
    target_shape: str = "ellipse",
    fps: int = 10,
) -> str:
    """Generate an animated GIF of a representative ablation episode with live beam and bioheat field."""
    obs, info = env.reset(seed=42, options={"shape": target_shape})
    controller.reset(obs, info)

    frames = []
    terminated, truncated = False, False

    while not (terminated or truncated) and len(frames) < 50:
        action = controller.select_action(obs, info)
        obs, r, terminated, truncated, info = env.step(action)

        # Composite frame
        rgb = np.zeros((env.grid_size, env.grid_size, 3), dtype=np.float32)
        # Red: Target
        rgb[:, :, 0] += env.target_mask * 0.6
        # Blue: Protected
        rgb[:, :, 2] += env.protected_mask * 0.7
        # Green: Damage
        rgb[:, :, 1] += env.damage * 0.8
        # Beam footprint overlay in Yellow
        beam = env._compute_beam_footprint(info["tool_pos"])
        rgb[:, :, 0] += beam * 0.5
        rgb[:, :, 1] += beam * 0.5
        rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        frames.append(rgb)

    if len(frames) == 0:
        return output_path

    # Save animated GIF using Pillow
    pil_frames = [Image.fromarray(f).resize((256, 256), Image.Resampling.NEAREST) for f in frames]
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )
    logger.info(f"Simulation animation GIF saved: {output_path} ({len(frames)} frames)")
    return output_path
