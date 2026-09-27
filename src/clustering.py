"""
Vision-Guided Laser Ablation: Unsupervised Representation Analysis
Module: src/clustering.py
"""

import logging
from typing import Dict, Any, Tuple, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("LaserAutonomy.Clustering")


def crop_region_of_interest(image_np: np.ndarray, box: list) -> np.ndarray:
    """Extract sub-image ROI corresponding to detected ablation bounding box."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = image_np.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((10, 10, image_np.shape[2] if image_np.ndim == 3 else 1), dtype=image_np.dtype)
    return image_np[y1:y2, x1:x2]


def perform_unsupervised_clustering(
    roi: np.ndarray,
    n_clusters: int = 3,
    method: str = "kmeans",
    random_state: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Fit unsupervised clustering (K-Means or GMM) on the spectral/PCA pixels of the ablation ROI.
    Returns pixel cluster label mask and cluster separation metrics.
    """
    h, w = roi.shape[:2]
    c = roi.shape[2] if roi.ndim == 3 else 1
    pixels = roi.reshape(-1, c).astype(np.float32)

    # Standardize features
    scaler = StandardScaler()
    norm_pixels = scaler.fit_transform(pixels)

    if method == "gmm":
        model = GaussianMixture(n_components=n_clusters, random_state=random_state)
        cluster_labels = model.fit_predict(norm_pixels)
    else:
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        cluster_labels = model.fit_predict(norm_pixels)

    # Evaluate clustering quality (subsample if large to keep snappy)
    sub_idx = np.random.choice(len(norm_pixels), min(500, len(norm_pixels)), replace=False)
    sub_data = norm_pixels[sub_idx]
    sub_labels = cluster_labels[sub_idx]

    try:
        sil_score = float(silhouette_score(sub_data, sub_labels))
        db_score = float(davies_bouldin_score(sub_data, sub_labels))
    except Exception:
        sil_score, db_score = 0.0, 0.0

    cluster_mask = cluster_labels.reshape(h, w)
    metrics = {
        "silhouette_score": round(sil_score, 4),
        "davies_bouldin_index": round(db_score, 4),
        "n_clusters": n_clusters,
        "method": method,
        "scientific_interpretation": (
            f"{n_clusters}-cluster segmentation delineates intra-ablation optical/thermal zones "
            f"(e.g., central core high thermal dose vs peripheral coagulation zone). These represent "
            f"spectral variance proxies and MUST NOT be labeled as histological necrosis or tumor clearance."
        ),
    }
    return cluster_mask, metrics
