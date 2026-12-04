"""Custom COCO parser, OpenCV preprocessing and PyTorch ``Dataset``.

Geometry conventions
--------------------
* COCO boxes are ``[x, y, w, h]``; internally we use ``xyxy`` in *edge*
  coordinates (pixel ``i`` covers ``[i, i + 1)``).
* Every spatial operation is expressed as a 3x3 matrix in edge coordinates:
  letterbox resize ``R`` followed by a random affine ``A`` -> ``M = A @ R``.
  The very same matrices are applied to the image (``warpAffine``), the
  masks (nearest neighbour) and the boxes (all four corners -> min/max), so
  they cannot drift apart.  ``cv2`` samples at pixel *centres*, hence
  ``to_cv_matrix`` conjugates the matrix by a half-pixel shift.

Run ``python dataset.py --selftest`` to verify box/mask consistency, or
``python dataset.py --ann ... --images ... --out debug/`` to dump augmented
samples with their boxes drawn.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_MEAN = (0.485, 0.456, 0.406)  # RGB
DEFAULT_STD = (0.229, 0.224, 0.225)
PAD_VALUE = 114


# --------------------------------------------------------------------------
# COCO parsing
# --------------------------------------------------------------------------


@dataclass
class Instance:
    """One usable annotation (degenerate / crowd ones are filtered out)."""
    box_xyxy: Tuple[float, float, float, float]
    label: int  # contiguous 0..C-1
    polygons: List[List[float]]


@dataclass
class ImageRecord:
    image_id: int
    file_name: str
    width: int
    height: int
    instances: List[Instance]


class CocoIndex:
    """Parses a COCO detection JSON into plain python structures."""

    def __init__(self, ann_file: Path) -> None:
        with open(ann_file, "r", encoding="utf-8") as handle:
            coco = json.load(handle)
        categories = sorted(coco["categories"], key=lambda c: c["id"])
        self.class_names: List[str] = [c["name"] for c in categories]
        self.cat_to_label = {c["id"]: i for i, c in enumerate(categories)}
        by_image: Dict[int, List[Instance]] = {}
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            polygons = [p for p in (ann.get("segmentation") or [])
                        if isinstance(p, list) and len(p) >= 6]
            by_image.setdefault(ann["image_id"], []).append(
                Instance((x, y, x + w, y + h),
                         self.cat_to_label[ann["category_id"]], polygons))
        self.records: Dict[int, ImageRecord] = {}
        for img in coco["images"]:
            instances = by_image.get(img["id"], [])
            if instances:  # images without labels are useless for training
                self.records[img["id"]] = ImageRecord(
                    img["id"], img["file_name"], img["width"], img["height"],
                    instances)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


# --------------------------------------------------------------------------
# Geometry helpers (pure numpy -> easy to unit-test)
# --------------------------------------------------------------------------


def letterbox_params(src_w: int, src_h: int,
                     out_size: int) -> Tuple[int, int, int, int]:
    """New size and padding for an aspect-preserving resize onto a square."""
    scale = out_size / max(src_w, src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    return new_w, new_h, (out_size - new_w) // 2, (out_size - new_h) // 2


def letterbox_matrix(src_w: int, src_h: int, out_size: int) -> np.ndarray:
    new_w, new_h, pad_x, pad_y = letterbox_params(src_w, src_h, out_size)
    return np.array([[new_w / src_w, 0, pad_x],
                     [0, new_h / src_h, pad_y],
                     [0, 0, 1]], dtype=np.float64)


def letterbox_image(image: np.ndarray, out_size: int,
                    interpolation: Optional[int] = None,
                    pad_value: int = PAD_VALUE) -> np.ndarray:
    h, w = image.shape[:2]
    new_w, new_h, pad_x, pad_y = letterbox_params(w, h, out_size)
    if interpolation is None:
        interpolation = cv2.INTER_AREA if new_w < w else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    shape = (out_size, out_size) + image.shape[2:]
    canvas = np.full(shape, pad_value, dtype=image.dtype)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas


@dataclass
class AugmentConfig:
    """Hyper-parameters of the random affine / photometric augmentation."""
    max_rotate_deg: float = 15.0
    scale_range: Tuple[float, float] = (0.8, 1.2)
    max_translate: float = 0.10   # fraction of the canvas
    max_shear_deg: float = 5.0
    flip_prob: float = 0.5
    affine_prob: float = 0.9
    brightness: float = 0.2       # alpha in [1-b, 1+b]
    contrast_shift: float = 20.0  # beta in [-c, c]
    min_visibility: float = 0.25  # keep boxes with >= 25% area left
    min_box_size: float = 2.0     # pixels
    max_tries: int = 8


def sample_affine_params(rng: np.random.Generator,
                         cfg: AugmentConfig) -> Dict[str, float]:
    apply = rng.random() < cfg.affine_prob
    return {
        "angle": rng.uniform(-cfg.max_rotate_deg, cfg.max_rotate_deg)
        if apply else 0.0,
        "scale": rng.uniform(*cfg.scale_range) if apply else 1.0,
        "shear": rng.uniform(-cfg.max_shear_deg, cfg.max_shear_deg)
        if apply else 0.0,
        "tx": rng.uniform(-cfg.max_translate, cfg.max_translate)
        if apply else 0.0,
        "ty": rng.uniform(-cfg.max_translate, cfg.max_translate)
        if apply else 0.0,
        "flip": bool(rng.random() < cfg.flip_prob),
    }


def build_affine_matrix(params: Dict[str, float], size: int) -> np.ndarray:
    """3x3 matrix (edge coords): flip -> shear -> rotate/scale -> translate."""
    centre = size / 2.0
    theta = math.radians(params["angle"])
    scale = params["scale"]
    rot = np.array([[scale * math.cos(theta), -scale * math.sin(theta), 0],
                    [scale * math.sin(theta), scale * math.cos(theta), 0],
                    [0, 0, 1]])
    shear = np.array([[1, math.tan(math.radians(params["shear"])), 0],
                      [0, 1, 0], [0, 0, 1]])
    to_origin = np.array([[1, 0, -centre], [0, 1, -centre], [0, 0, 1]])
    back = np.array([[1, 0, centre + params["tx"] * size],
                     [0, 1, centre + params["ty"] * size], [0, 0, 1]])
    flip = np.eye(3)
    if params["flip"]:
        flip = np.array([[-1, 0, size], [0, 1, 0], [0, 0, 1]], dtype=float)
    return back @ rot @ shear @ to_origin @ flip


def to_cv_matrix(matrix_edge: np.ndarray) -> np.ndarray:
    """Edge-coordinate 3x3 -> 2x3 matrix for cv2 (pixel-centre coordinates)."""
    shift = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]])
    unshift = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    return (shift @ matrix_edge @ unshift)[:2]


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    ones = np.ones((len(points), 1))
    return (np.hstack([points, ones]) @ matrix.T)[:, :2]


def transform_boxes(boxes: np.ndarray, matrix: np.ndarray, canvas: int,
                    min_visibility: float = 0.25, min_size: float = 2.0
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Apply ``matrix`` to xyxy boxes using *all four corners*.

    Returns the clipped boxes and a boolean keep-mask.  A box is dropped when
    less than ``min_visibility`` of its (transformed) area stays on canvas or
    when it becomes smaller than ``min_size`` pixels.
    """
    if len(boxes) == 0:
        return boxes.reshape(0, 4), np.zeros(0, dtype=bool)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    corners = np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1),
                        np.stack([x2, y2], 1), np.stack([x1, y2], 1)], 1)
    flat = transform_points(corners.reshape(-1, 2), matrix).reshape(-1, 4, 2)
    new = np.concatenate([flat.min(axis=1), flat.max(axis=1)], axis=1)
    full_area = (new[:, 2] - new[:, 0]) * (new[:, 3] - new[:, 1])
    clipped = new.copy()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, canvas)
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, canvas)
    w = clipped[:, 2] - clipped[:, 0]
    h = clipped[:, 3] - clipped[:, 1]
    visible = (w * h) / np.maximum(full_area, 1e-9)
    keep = (visible >= min_visibility) & (w >= min_size) & (h >= min_size)
    return clipped, keep


def rasterize_polygons(polygons: Sequence[Sequence[float]],
                       matrix: np.ndarray, canvas: int) -> np.ndarray:
    """Fill polygons (original-image coords) after applying ``matrix``."""
    mask = np.zeros((canvas, canvas), dtype=np.uint8)
    for poly in polygons:
        pts = transform_points(np.asarray(poly, np.float64).reshape(-1, 2),
                               matrix)
        pts = np.round(pts - 0.5).astype(np.int32)  # edge -> pixel index
        cv2.fillPoly(mask, [pts], 1)
    return mask


def box_to_polygon(box: Sequence[float]) -> List[float]:
    x1, y1, x2, y2 = box
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def photometric_jitter(image: np.ndarray, rng: np.random.Generator,
                       cfg: AugmentConfig) -> np.ndarray:
    alpha = rng.uniform(1 - cfg.brightness, 1 + cfg.brightness)
    beta = rng.uniform(-cfg.contrast_shift, cfg.contrast_shift)
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def normalize_image(image_bgr: np.ndarray, mean: Sequence[float],
                    std: Sequence[float]) -> np.ndarray:
    """BGR uint8 HWC -> RGB float32 CHW, scaled to [0,1] then standardised."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def denormalize_image(chw: np.ndarray, mean: Sequence[float] = DEFAULT_MEAN,
                      std: Sequence[float] = DEFAULT_STD) -> np.ndarray:
    """Inverse of ``normalize_image`` -> BGR uint8 HWC (for visualisation)."""
    rgb = chw.transpose(1, 2, 0) * np.asarray(std) + np.asarray(mean)
    rgb = (rgb.clip(0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def preprocess_sample(image_bgr: np.ndarray, boxes_xyxy: np.ndarray,
                      labels: np.ndarray,
                      polygons: Optional[List[List[List[float]]]],
                      out_size: int, rng: Optional[np.random.Generator],
                      cfg: Optional[AugmentConfig]) -> Dict[str, Any]:
    """Resize (+ optionally augment) one sample, keeping targets in sync.

    ``rng`` / ``cfg`` = ``None`` disables augmentation (validation mode).
    ``polygons`` (per-instance list of polygons) is optional; when given the
    result contains instance masks of shape ``(N, out, out)``.
    """
    h, w = image_bgr.shape[:2]
    resize_m = letterbox_matrix(w, h, out_size)
    base_img = letterbox_image(image_bgr, out_size)
    base_boxes, _ = transform_boxes(boxes_xyxy, resize_m, out_size, 0.0, 0.0)
    matrix, keep = resize_m, np.ones(len(base_boxes), dtype=bool)
    boxes = base_boxes
    image = base_img

    if rng is not None and cfg is not None:
        for _ in range(cfg.max_tries):
            params = sample_affine_params(rng, cfg)
            aff = build_affine_matrix(params, out_size)
            cand, cand_keep = transform_boxes(
                base_boxes, aff, out_size, cfg.min_visibility, cfg.min_box_size)
            if cand_keep.any():
                matrix, boxes, keep = aff @ resize_m, cand, cand_keep
                image = cv2.warpAffine(
                    base_img, to_cv_matrix(aff), (out_size, out_size),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(PAD_VALUE,) * 3)
                break
        image = photometric_jitter(image, rng, cfg)

    result: Dict[str, Any] = {
        "image": image,
        "boxes": boxes[keep].astype(np.float32),
        "labels": labels[keep].astype(np.int64),
        "matrix": matrix,
        "keep": keep,
    }
    if polygons is not None:
        masks = []
        for i in np.where(keep)[0]:
            polys = polygons[i] or [box_to_polygon(boxes_xyxy[i])]
            mask = rasterize_polygons(polys, resize_m, out_size)
            if matrix is not resize_m:  # warp with nearest neighbour
                mask = cv2.warpAffine(
                    mask, to_cv_matrix(matrix @ np.linalg.inv(resize_m)),
                    (out_size, out_size), flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            masks.append(mask)
        result["masks"] = (np.stack(masks) if masks else
                           np.zeros((0, out_size, out_size), np.uint8))
    return result


# --------------------------------------------------------------------------
# PyTorch Dataset
# --------------------------------------------------------------------------


class CocoDataset(Dataset):
    """Reads a COCO JSON and yields ``(image_tensor, target_dict)``.

    ``target`` holds ``boxes`` (N,4 xyxy in output-canvas pixels), ``labels``
    (N,), ``image_id`` and, if ``return_masks``, ``masks`` (N,H,W uint8).
    Augmentation randomness is derived from ``(seed, epoch, index)`` so runs
    are reproducible independent of the number of DataLoader workers.
    """

    def __init__(self, ann_file: Path, image_root: Path,
                 image_ids: Optional[Sequence[int]] = None,
                 img_size: int = 256, augment: bool = False,
                 return_masks: bool = False, seed: int = 42,
                 aug_cfg: Optional[AugmentConfig] = None,
                 mean: Sequence[float] = DEFAULT_MEAN,
                 std: Sequence[float] = DEFAULT_STD) -> None:
        self.index = CocoIndex(Path(ann_file))
        self.image_root = Path(image_root)
        ids = sorted(self.index.records) if image_ids is None else list(image_ids)
        missing = [i for i in ids if i not in self.index.records]
        if missing:
            raise KeyError(f"image ids without annotations: {missing[:5]}")
        self.image_ids = ids
        self.img_size = img_size
        self.augment = augment
        self.return_masks = return_masks
        self.seed = seed
        self.epoch = 0
        self.aug_cfg = aug_cfg or AugmentConfig()
        self.mean, self.std = mean, std

    @property
    def class_names(self) -> List[str]:
        return self.index.class_names

    @property
    def num_classes(self) -> int:
        return self.index.num_classes

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        record = self.index.records[self.image_ids[idx]]
        path = self.image_root / record.file_name
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        if image.shape[:2] != (record.height, record.width):
            raise ValueError(f"{path.name}: file size {image.shape[:2]} does "
                             f"not match COCO ({record.height}, {record.width})")
        boxes = np.array([i.box_xyxy for i in record.instances], np.float64)
        labels = np.array([i.label for i in record.instances], np.int64)
        polygons = ([i.polygons for i in record.instances]
                    if self.return_masks else None)
        rng = (np.random.default_rng([self.seed, self.epoch, idx])
               if self.augment else None)
        out = preprocess_sample(image, boxes, labels, polygons, self.img_size,
                                rng, self.aug_cfg if self.augment else None)
        tensor = torch.from_numpy(
            normalize_image(out["image"], self.mean, self.std))
        target: Dict[str, Any] = {
            "boxes": torch.from_numpy(out["boxes"]),
            "labels": torch.from_numpy(out["labels"]),
            "image_id": record.image_id,
        }
        if self.return_masks:
            target["masks"] = torch.from_numpy(out["masks"])
        return tensor, target


def collate_fn(batch: Sequence[Tuple[torch.Tensor, Dict[str, Any]]]
               ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Stack images; keep the variable-length targets as a list."""
    images = torch.stack([item[0] for item in batch])
    return images, [item[1] for item in batch]


# --------------------------------------------------------------------------
# Visualisation + self-test + CLI
# --------------------------------------------------------------------------


def draw_boxes(image_bgr: np.ndarray, boxes: np.ndarray,
               labels: Sequence[int], names: Sequence[str],
               color: Tuple[int, int, int] = (0, 220, 0)) -> np.ndarray:
    canvas = image_bgr.copy()
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        cv2.putText(canvas, names[int(label)][:14], (x1, max(10, y1 - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return canvas


def run_selftest(trials: int = 300, tol: float = 2.0) -> float:
    """Boxes from 4-corner transforms must match boxes of warped masks."""
    rng = np.random.default_rng(0)
    cfg = AugmentConfig(affine_prob=1.0, min_visibility=0.99)
    worst = 0.0
    for _ in range(trials):
        w, h = int(rng.integers(300, 900)), int(rng.integers(300, 900))
        image = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        x1, y1 = rng.uniform(0.2, 0.4) * w, rng.uniform(0.2, 0.4) * h
        x2, y2 = x1 + rng.uniform(0.2, 0.3) * w, y1 + rng.uniform(0.2, 0.3) * h
        boxes = np.array([[x1, y1, x2, y2]])
        out = preprocess_sample(image, boxes, np.array([0]),
                                [[box_to_polygon(boxes[0])]], 256, rng, cfg)
        if not len(out["boxes"]):
            continue
        ys, xs = np.where(out["masks"][0] > 0)
        mask_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        worst = max(worst, float(np.abs(mask_box - out["boxes"][0]).max()))
    assert worst <= tol, f"box/mask mismatch: {worst:.2f}px > {tol}px"
    print(f"selftest OK: max |box - mask_box| = {worst:.2f}px over "
          f"{trials} random affine transforms")
    return worst


def dump_samples(ann: Path, images: Path, out_dir: Path, count: int,
                 img_size: int, seed: int) -> None:
    ds = CocoDataset(ann, images, img_size=img_size, augment=True,
                     return_masks=True, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(min(count, len(ds))):
        tensor, target = ds[i]
        img = denormalize_image(tensor.numpy())
        overlay = img.copy()
        for mask in target["masks"].numpy():
            overlay[mask > 0] = (0.6 * overlay[mask > 0]
                                 + 0.4 * np.array([0, 0, 255])).astype(np.uint8)
        vis = draw_boxes(overlay, target["boxes"].numpy(),
                         target["labels"].numpy(), ds.class_names)
        cv2.imwrite(str(out_dir / f"aug_{i:03d}.jpg"), vis)
    print(f"wrote {min(count, len(ds))} augmented previews to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--ann", type=Path,
                        default=Path("data/annotations/coco.json"))
    parser.add_argument("--images", type=Path,
                        default=Path("data/raw/images"))
    parser.add_argument("--out", type=Path, default=Path("data/debug_aug"))
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.selftest:
        run_selftest()
    else:
        dump_samples(args.ann, args.images, args.out, args.n, args.img_size,
                     args.seed)


if __name__ == "__main__":
    main()
