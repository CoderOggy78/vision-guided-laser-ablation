"""
Vision-Guided Laser Ablation: PyTorch Dataset for Real-Image Perception
Module: src/dataset.py
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

logger = logging.getLogger("LaserAutonomy.Dataset")


class LaserAblationDataset(Dataset):
    """
    PyTorch Dataset for Laser Thermal Ablation Object Detection.
    Loads real PCA/t-SNE projected images and COCO bounding boxes.
    Properly handles negative samples (baseline frames with no ablation).
    """

    def __init__(
        self,
        img_dir: str,
        annotation_file: Optional[str] = None,
        meta_df: Optional[Any] = None,
        transforms=None,
    ):
        self.img_dir = img_dir
        self.transforms = transforms
        self.samples = []

        if meta_df is not None:
            # Group metadata by image
            gb = meta_df.groupby("img_name")
            for img_name, group in gb:
                img_path = group["img_path"].iloc[0]
                if not os.path.exists(img_path):
                    # Check relative to img_dir
                    alt_path = os.path.join(img_dir, img_name)
                    if os.path.exists(alt_path):
                        img_path = alt_path

                boxes = []
                for _, row in group.iterrows():
                    if pd_not_na(row.get("x1")) and pd_not_na(row.get("y1")):
                        x1 = float(row["x1"])
                        y1 = float(row["y1"])
                        x2 = float(row["x2"])
                        y2 = float(row["y2"])
                        if x2 > x1 and y2 > y1:
                            boxes.append([x1, y1, x2, y2])

                self.samples.append({
                    "img_path": img_path,
                    "img_name": img_name,
                    "boxes": boxes,
                    "study": group["study"].iloc[0] if "study" in group else "unknown",
                    "organ": group["body_part"].iloc[0] if "body_part" in group else "unknown",
                    "temperature": group["temperature"].iloc[0] if "temperature" in group else "unknown",
                })
        elif annotation_file and os.path.exists(annotation_file):
            with open(annotation_file, "r") as f:
                coco_data = json.load(f)

            # Map image_id to annotations
            img_to_anns = {}
            for ann in coco_data.get("annotations", []):
                im_id = ann["image_id"]
                if im_id not in img_to_anns:
                    img_to_anns[im_id] = []
                bbox = ann["bbox"]  # [x, y, w, h]
                x1, y1, w, h = bbox
                if w > 0 and h > 0:
                    img_to_anns[im_id].append([x1, y1, x1 + w, y1 + h])

            for img_info in coco_data.get("images", []):
                im_id = img_info["id"]
                fn = img_info["file_name"]
                img_path = os.path.join(img_dir, fn)
                self.samples.append({
                    "img_path": img_path,
                    "img_name": fn,
                    "boxes": img_to_anns.get(im_id, []),
                    "study": "unknown",
                    "organ": "unknown",
                    "temperature": "unknown",
                })
        else:
            logger.warning(f"No valid annotation file or metadata provided for {img_dir}.")

        logger.info(f"LaserAblationDataset initialized with {len(self.samples)} images.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        sample = self.samples[idx]
        img_path = sample["img_path"]

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found at: {img_path}")

        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        # Convert to tensor
        img_tensor = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).permute(2, 0, 1)

        raw_boxes = sample["boxes"]
        if len(raw_boxes) > 0:
            boxes = torch.as_tensor(raw_boxes, dtype=torch.float32)
            # Clip to image bounds
            boxes[:, 0] = torch.clamp(boxes[:, 0], 0, w)
            boxes[:, 1] = torch.clamp(boxes[:, 1], 0, h)
            boxes[:, 2] = torch.clamp(boxes[:, 2], 0, w)
            boxes[:, 3] = torch.clamp(boxes[:, 3], 0, h)
            # Ensure valid boxes
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[keep]
            num_objs = len(boxes)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            num_objs = 0

        if num_objs > 0:
            labels = torch.ones((num_objs,), dtype=torch.int64)  # 1 for Ablation
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
            iscrowd = torch.zeros((num_objs,), dtype=torch.int64)
        else:
            labels = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": iscrowd,
            "orig_size": torch.tensor([h, w]),
            "study": sample["study"],
            "organ": sample["organ"],
            "temperature": sample["temperature"],
        }

        if self.transforms:
            img_tensor, target = self.transforms(img_tensor, target)

        return img_tensor, target


def pd_not_na(val) -> bool:
    """Helper to check for non-NaN values."""
    if val is None:
        return False
    try:
        return not np.isnan(float(val))
    except (ValueError, TypeError):
        return False


def collate_fn(batch):
    """Custom collate function for object detection batches."""
    return tuple(zip(*batch))
