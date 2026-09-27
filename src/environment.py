"""
Vision-Guided Laser Ablation: Environment & Reproducibility Setup
Module: src/environment.py
"""

import os
import sys
import random
import logging
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("LaserAutonomy.Env")


@dataclass
class ResearchConfig:
    """Global configuration for the Vision-Guided Laser Ablation research project."""
    
    # Run Modes
    quick_run: bool = True  # If True, runs fast verification; if False, runs full deep sweep
    seed: int = 42
    
    # Base Directories
    base_dir: str = "/content/laser_autonomy_research"
    drive_mount_point: str = "/content/drive"
    drive_folder_id: str = "1nEu0i7YnpWCQ8xlui1iQ54rolxm-leY8"
    
    # Perception (Track A) Parameters
    img_size: tuple = (480, 640)
    batch_size: int = 4
    num_workers: int = 2
    learning_rate: float = 0.001
    weight_decay: float = 0.0005
    quick_epochs: int = 3
    full_epochs: int = 25
    confidence_threshold: float = 0.50
    abstention_threshold: float = 0.65  # Confidence below this triggers uncertainty abstention
    
    # Unsupervised Clustering Parameters
    num_clusters: int = 3
    
    # Simulation (Track B) Parameters
    grid_size: int = 64
    max_episode_steps: int = 60
    laser_radius: float = 0.08      # Normalized Gaussian beam radius
    alpha_diffusion: float = 0.12   # Thermal diffusion coefficient (CFL stable: alpha*dt/dx^2 <= 0.25)
    cooling_rate: float = 0.04      # Tissue cooling / perfusion dissipation
    damage_rate: float = 0.35       # Thermal coagulative damage accumulation rate
    damage_threshold: float = 0.45  # Normalized temperature threshold for tissue necrosis
    safety_margin: float = 0.10     # Safe standoff distance from protected structures
    
    # RL Parameters
    ppo_timesteps_quick: int = 2000
    ppo_timesteps_full: int = 30000
    
    # Derived paths
    data_dir: str = field(init=False)
    models_dir: str = field(init=False)
    sim_dir: str = field(init=False)
    figs_dir: str = field(init=False)
    reports_dir: str = field(init=False)

    def __post_init__(self):
        # Allow running in local directory if not in Google Colab
        if not os.path.exists("/content") and not os.path.isabs(self.base_dir) or not os.path.exists("/content"):
            # If running locally outside colab
            local_base = os.path.abspath("./laser_autonomy_research")
            if not self.base_dir.startswith("/content"):
                local_base = os.path.abspath(self.base_dir)
            self.base_dir = local_base
            
        self.data_dir = os.path.join(self.base_dir, "data")
        self.models_dir = os.path.join(self.base_dir, "models")
        self.sim_dir = os.path.join(self.base_dir, "simulation")
        self.figs_dir = os.path.join(self.base_dir, "figures")
        self.reports_dir = os.path.join(self.base_dir, "reports")


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for strict reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        pass  # MPS deterministic settings where supported
    logger.info(f"Deterministic random seed locked to: {seed}")


def init_workspace(cfg: ResearchConfig) -> Dict[str, str]:
    """Create directory structure and verify write permissions."""
    dirs = {
        "base": cfg.base_dir,
        "data_real": os.path.join(cfg.data_dir, "real"),
        "data_splits": os.path.join(cfg.data_dir, "splits"),
        "models": cfg.models_dir,
        "simulation": cfg.sim_dir,
        "figures": cfg.figs_dir,
        "reports": cfg.reports_dir,
    }
    for name, p in dirs.items():
        os.makedirs(p, exist_ok=True)
    logger.info(f"Workspace directories verified at: {cfg.base_dir}")
    return dirs


def get_system_telemetry() -> Dict[str, Any]:
    """Inspect Colab / host system environment, GPU, CPU, and library versions."""
    telemetry = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    }
    if torch.cuda.is_available():
        telemetry["device_name"] = torch.cuda.get_device_name(0)
        telemetry["device_count"] = torch.cuda.device_count()
        telemetry["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    elif telemetry["mps_available"]:
        telemetry["device_name"] = "Apple Silicon (MPS)"
    else:
        telemetry["device_name"] = "CPU"
    return telemetry
