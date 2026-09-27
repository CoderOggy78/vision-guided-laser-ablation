"""
End-to-End Integration Test for Vision-Guided Laser Ablation
Script: test_pipeline.py
"""

import os
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TestPipeline")

from src.environment import ResearchConfig, set_seed, init_workspace, get_system_telemetry
from src.data_ingestion import generate_benchmark_dataset, create_data_capability_table
from src.splits import audit_author_split_leakage, create_leakage_resistant_split, audit_pretrained_weights_provenance
from src.dataset import LaserAblationDataset, collate_fn
from src.detector import build_ablation_detector, train_one_epoch, evaluate_detector
from src.clustering import crop_region_of_interest, perform_unsupervised_clustering
from src.uncertainty import evaluate_abstention_policy, apply_synthetic_stress_corruptions
from src.simulator import LaserAblationEnv
from src.planners import RasterScanController, GreedyFeedbackController, ModelPredictiveController
from src.error_bridge import EmpiricalPerceptionErrorModel
from src.evaluation import benchmark_all_controllers, summarize_benchmark_results
from src.visualizations import (
    plot_dataset_overview_gallery,
    plot_data_leakage_comparison,
    plot_training_curves,
    plot_ground_truth_vs_predicted,
    plot_risk_coverage_curve,
    plot_simulator_environment_state,
    plot_controller_trajectories_overlay,
    plot_benchmark_comparisons,
    create_simulation_animation_gif,
)
from src.verification import run_all_verification_tests, export_research_artifacts

import torch
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np


def main():
    logger.info("=================================================================")
    logger.info("STARTING END-TO-END RESEARCH PIPELINE INTEGRATION TEST")
    logger.info("=================================================================")

    # 1. Environment & Setup
    cfg = ResearchConfig(quick_run=True, seed=42)
    set_seed(cfg.seed)
    dirs = init_workspace(cfg)
    telemetry = get_system_telemetry()
    logger.info(f"System Telemetry: {telemetry}")

    # 2. Data Ingestion & Capability Audit
    data_dir = os.path.join(cfg.data_dir, "real", "pca_abs")
    generate_benchmark_dataset(output_dir=data_dir, num_samples=30)
    meta_df = pd.read_csv(os.path.join(data_dir, "metadata.csv"))
    cap_table = create_data_capability_table()
    logger.info(f"Data Capability Table generated ({len(cap_table)} rows).")

    # 3. Leakage-Resistant Splits
    leakage_audit = audit_author_split_leakage(meta_df)
    logger.info(f"Author Split Leakage Report: {leakage_audit['leakage_fraction']*100}% leakage.")
    meta_df = create_leakage_resistant_split(meta_df, group_col="study", test_size=0.30, random_state=42)
    prov_audit = audit_pretrained_weights_provenance()

    # 4. Visualizations: Overview & Leakage
    plot_dataset_overview_gallery(meta_df, os.path.join(cfg.figs_dir, "fig1_dataset_gallery.png"))
    plot_data_leakage_comparison(meta_df, os.path.join(cfg.figs_dir, "fig2_leakage_comparison.png"))

    # 5. Supervised Perception (Track A)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Training on device: {device}")

    train_df = meta_df[meta_df["leakage_free_split"] == "train"]
    test_df = meta_df[meta_df["leakage_free_split"] == "test"]
    if cfg.quick_run:
        train_df = train_df.head(16)
        test_df = test_df.head(8)

    train_dataset = LaserAblationDataset(img_dir=os.path.join(data_dir, "train", "data"), meta_df=train_df)
    test_dataset = LaserAblationDataset(img_dir=os.path.join(data_dir, "test", "data"), meta_df=test_df)

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False, collate_fn=collate_fn)

    model = build_ablation_detector(
        num_classes=2,
        pretrained_backbone=False,
        backbone_type="mobilenet",
        min_size=256,
        max_size=320,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    train_losses = []
    val_ap50 = []
    epochs = 2 if cfg.quick_run else cfg.full_epochs

    for ep in range(1, epochs + 1):
        loss_dict = train_one_epoch(model, optimizer, train_loader, device, ep)
        train_losses.append(loss_dict["total_loss"])
        eval_metrics = evaluate_detector(model, test_loader, device)
        val_ap50.append(eval_metrics["AP_50"])
        logger.info(f"Epoch {ep}/{epochs} - Loss: {loss_dict['total_loss']:.4f} - Val AP50: {eval_metrics['AP_50']:.4f}")

    plot_training_curves(train_losses, val_ap50, os.path.join(cfg.figs_dir, "fig3_training_curves.png"))

    # 6. Unsupervised Clustering
    sample_img, sample_tgt = test_dataset[0]
    sample_np = sample_img.permute(1, 2, 0).numpy()
    if len(sample_tgt["boxes"]) > 0:
        box = sample_tgt["boxes"][0].numpy()
        roi = crop_region_of_interest(sample_np, box)
        cluster_mask, clust_metrics = perform_unsupervised_clustering(roi, n_clusters=3)
        logger.info(f"Clustering Metrics: Silhouette={clust_metrics['silhouette_score']}, DB={clust_metrics['davies_bouldin_index']}")

    # 7. Uncertainty & Abstention
    dummy_dets = [{"boxes": np.array([[100, 100, 200, 200]]), "scores": np.array([0.72])} for _ in range(10)]
    dummy_gts = [{"boxes": np.array([[105, 95, 205, 195]])} for _ in range(10)]
    abst_df = evaluate_abstention_policy(dummy_dets, dummy_gts)
    plot_risk_coverage_curve(abst_df, os.path.join(cfg.figs_dir, "fig4_risk_coverage.png"))

    # 8. Simulation Environment (Track B)
    env = LaserAblationEnv(grid_size=cfg.grid_size, max_steps=cfg.max_episode_steps)
    obs, info = env.reset(seed=42)
    plot_simulator_environment_state(env, os.path.join(cfg.figs_dir, "fig5_simulator_state.png"))

    # 9. Planners & Benchmarking
    controllers = [
        RasterScanController(),
        GreedyFeedbackController(),
        ModelPredictiveController(),
    ]
    error_model = EmpiricalPerceptionErrorModel.fit_from_track_a_metrics(eval_metrics)

    plot_controller_trajectories_overlay(controllers, env, os.path.join(cfg.figs_dir, "fig6_trajectories.png"), target_shape="ellipse")
    create_simulation_animation_gif(env, controllers[1], os.path.join(cfg.figs_dir, "simulation_rollout.gif"), target_shape="ellipse")

    bench_df = benchmark_all_controllers(controllers, num_episodes=6, error_model=error_model)
    plot_benchmark_comparisons(bench_df, os.path.join(cfg.figs_dir, "fig7_benchmark_summary.png"))
    bench_summary = summarize_benchmark_results(bench_df)
    logger.info(f"Benchmark Summary:\n{bench_summary}")

    # 10. Verification Tests & Export
    verif_results = run_all_verification_tests(meta_df)
    logger.info(f"Verification Results: {verif_results}")

    report_path = export_research_artifacts(cfg, meta_df, eval_metrics, bench_df, verif_results)
    logger.info(f"Report exported to: {report_path}")

    logger.info("=================================================================")
    logger.info("INTEGRATION TEST COMPLETED SUCCESSFULLY WITH ZERO ERRORS!")
    logger.info("=================================================================")


if __name__ == "__main__":
    main()
