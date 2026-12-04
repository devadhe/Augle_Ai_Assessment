"""Phase 1: Playwright scraping, zero-shot auto-labelling and COCO export.

Stages (each can be run on its own)::

    python collect_and_annotate.py scrape   --target 180
    python collect_and_annotate.py annotate --with-sam
    python collect_and_annotate.py validate --ann data/annotations/coco.json
    python collect_and_annotate.py all

Heavy dependencies (playwright, torch, transformers) are imported lazily so
that ``validate_coco`` can be imported by other modules without them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import quote_plus

import cv2
import numpy as np
from PIL import Image

LOGGER = logging.getLogger("collect_and_annotate")

COMMONS = "https://commons.wikimedia.org"
SEARCH_URL = (
    COMMONS + "/w/index.php?search={query}&title=Special:Search"
    "&profile=advanced&fulltext=1&ns6=1&limit=100&offset={offset}"
)
DEFAULT_QUERIES = [
    "printed circuit board",
    "circuit board electronics",
    "motherboard",
    "Arduino board",
    "Raspberry Pi board",
    "PCB SMD components",
    "electronic circuit macro",
]
DEFAULT_CLASSES = [
    "circuit board",
    "integrated circuit chip",
    "capacitor",
    "connector",
]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
MAX_SIDE = 2048  # downscale gigantic originals to keep RAM / disk sane

# --------------------------------------------------------------------------
# Part 1 - Playwright scraper
# --------------------------------------------------------------------------


def average_hash(image_bgr: np.ndarray, hash_size: int = 8) -> int:
    """Tiny perceptual hash used to drop near-duplicate downloads."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size, hash_size),
                       interpolation=cv2.INTER_AREA)
    bits = (small > small.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def fetch_bytes(context: Any, url: str, retries: int = 3,
                backoff: float = 3.0) -> Optional[bytes]:
    """GET through the browser context, retrying on 429 / 5xx."""
    for attempt in range(retries):
        try:
            response = context.request.get(url, timeout=60_000)
        except Exception as exc:  # playwright raises its own Error type
            LOGGER.warning("request failed (%s): %s", url, exc)
            time.sleep(backoff * (attempt + 1))
            continue
        if response.ok:
            return response.body()
        if response.status == 429 or response.status >= 500:
            time.sleep(backoff * (attempt + 1) * 2)
            continue
        LOGGER.warning("HTTP %s for %s", response.status, url)
        return None
    return None


def list_file_pages(page: Any, query: str, offset: int) -> List[str]:
    """Return ``/wiki/File:...`` links found on one Commons search page."""
    url = SEARCH_URL.format(query=quote_plus(query), offset=offset)
    page.goto(url, wait_until="domcontentloaded")
    hrefs = page.eval_on_selector_all(
        "a[href^='/wiki/File:']",
        "els => Array.from(new Set(els.map(e => e.getAttribute('href'))))",
    )
    cleaned = [h.split("#")[0] for h in hrefs]
    return [h for h in cleaned if h.lower().endswith(IMAGE_EXTENSIONS)]


def resolve_original_url(page: Any, file_href: str) -> Optional[str]:
    """Open a File: page and return the URL of the full-resolution image."""
    page.goto(COMMONS + file_href, wait_until="domcontentloaded")
    return page.evaluate(
        """() => {
            const a = document.querySelector('.fullImageLink a');
            if (a) return a.href;
            const m = document.querySelector('meta[property="og:image"]');
            return m ? m.content : null;
        }"""
    )


def scrape_images(out_dir: Path, queries: Sequence[str], target: int,
                  min_side: int, delay: float, contact: str,
                  headless: bool = True, max_offset: int = 400) -> List[Dict]:
    """Scrape ``target`` high-resolution images from Wikimedia Commons."""
    from playwright.sync_api import sync_playwright  # lazy import

    out_dir.mkdir(parents=True, exist_ok=True)
    user_agent = f"AugleInternAssignmentBot/1.0 (educational use; {contact})"
    records: List[Dict] = []
    seen_pages: set = set()
    seen_sha: set = set()
    seen_hash: List[int] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(user_agent=user_agent)
        page = context.new_page()
        for query in queries:
            for offset in range(0, max_offset, 100):
                if len(records) >= target:
                    break
                try:
                    hrefs = list_file_pages(page, query, offset)
                except Exception as exc:
                    LOGGER.warning("search failed (%s @%d): %s",
                                   query, offset, exc)
                    break
                if not hrefs:
                    break
                time.sleep(delay)
                for href in hrefs:
                    if len(records) >= target:
                        break
                    if href in seen_pages:
                        continue
                    seen_pages.add(href)
                    record = _download_one(
                        page, context, href, out_dir, len(records) + 1,
                        min_side, seen_sha, seen_hash)
                    if record:
                        record["query"] = query
                        records.append(record)
                        LOGGER.info("[%d/%d] saved %s", len(records), target,
                                    record["file_name"])
                    time.sleep(delay)
        browser.close()

    meta_path = out_dir.parent / "metadata.json"
    meta_path.write_text(json.dumps(records, indent=2))
    LOGGER.info("Scraped %d images -> %s", len(records), out_dir)
    return records


def _download_one(page: Any, context: Any, href: str, out_dir: Path,
                  index: int, min_side: int, seen_sha: set,
                  seen_hash: List[int]) -> Optional[Dict]:
    """Download, validate and store a single image. Returns its metadata."""
    try:
        image_url = resolve_original_url(page, href)
    except Exception as exc:
        LOGGER.warning("file page failed (%s): %s", href, exc)
        return None
    if not image_url:
        return None
    payload = fetch_bytes(context, image_url)
    if payload is None:
        return None
    sha = hashlib.sha1(payload).hexdigest()
    if sha in seen_sha:
        return None
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height, width = image.shape[:2]
    if min(height, width) < min_side:
        return None
    long_side = max(height, width)
    if long_side > MAX_SIDE:
        scale = MAX_SIDE / long_side
        image = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
        height, width = image.shape[:2]
    phash = average_hash(image)
    if any(hamming(phash, other) <= 3 for other in seen_hash):
        return None
    seen_sha.add(sha)
    seen_hash.append(phash)
    file_name = f"img_{index:04d}.jpg"
    cv2.imwrite(str(out_dir / file_name), image,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return {
        "file_name": file_name,
        "width": width,
        "height": height,
        "source_page": COMMONS + href,
        "source_url": image_url,
        "sha1": sha,
    }


# --------------------------------------------------------------------------
# Part 2 - zero-shot auto-labelling (Grounding DINO + optional SAM)
# --------------------------------------------------------------------------


@dataclass
class Detection:
    box_xyxy: List[float]
    score: float
    class_index: int
    polygons: Optional[List[List[float]]] = None
    mask_area: Optional[float] = None


def iou_one_to_many(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray,
             iou_threshold: float) -> List[int]:
    """Plain greedy non-maximum suppression."""
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size:
        best = order[0]
        keep.append(int(best))
        if order.size == 1:
            break
        ious = iou_one_to_many(boxes[best], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]
    return keep


def match_label(raw: str, classes: Sequence[str]) -> Optional[int]:
    """Map the free-text phrase returned by Grounding DINO to a class id."""
    raw = raw.lower().strip()
    if not raw:
        return None
    best: Optional[int] = None
    for index, name in enumerate(classes):
        if name in raw and (best is None
                            or len(name) > len(classes[best])):
            best = index
    if best is not None:
        return best
    tokens = set(raw.split())
    overlaps = [len(tokens & set(name.split())) for name in classes]
    if max(overlaps) > 0:
        return int(np.argmax(overlaps))
    return None


class GroundingDinoLabeler:
    """Open-vocabulary detector: text prompt -> boxes (HF transformers)."""

    def __init__(self, classes: Sequence[str], device: str,
                 model_id: str = "IDEA-Research/grounding-dino-tiny",
                 box_threshold: float = 0.30, text_threshold: float = 0.25,
                 nms_iou: float = 0.5, max_det: int = 25,
                 min_area_ratio: float = 0.0005) -> None:
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection,
                                  AutoProcessor)
        self.torch = torch
        self.classes = list(classes)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = (AutoModelForZeroShotObjectDetection
                      .from_pretrained(model_id).to(device).eval())
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.min_area_ratio = min_area_ratio
        # Grounding DINO expects lower-case phrases separated by " . "
        self.prompt = " . ".join(c.lower() for c in self.classes) + " ."

    def detect(self, image_rgb: np.ndarray) -> List[Detection]:
        torch = self.torch
        height, width = image_rgb.shape[:2]
        pil = Image.fromarray(image_rgb)
        inputs = self.processor(images=pil, text=self.prompt,
                                return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        kwargs = dict(text_threshold=self.text_threshold,
                      target_sizes=[(height, width)])
        try:  # transformers <= 4.50
            results = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids,
                box_threshold=self.box_threshold, **kwargs)[0]
        except TypeError:  # newer releases renamed the argument
            results = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids,
                threshold=self.box_threshold, **kwargs)[0]
        labels = results.get("text_labels", results["labels"])
        boxes = results["boxes"].cpu().numpy().astype(np.float64)
        scores = results["scores"].cpu().numpy().astype(np.float64)
        return self._postprocess(boxes, scores, labels, width, height)

    def _postprocess(self, boxes: np.ndarray, scores: np.ndarray,
                     labels: Sequence[str], width: int,
                     height: int) -> List[Detection]:
        detections: List[Detection] = []
        if len(boxes) == 0:
            return detections
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        class_ids = np.array(
            [-1 if (c := match_label(str(l), self.classes)) is None else c
             for l in labels])
        for class_id in set(class_ids.tolist()) - {-1}:
            idx = np.where(class_ids == class_id)[0]
            for k in nms_xyxy(boxes[idx], scores[idx], self.nms_iou):
                box = boxes[idx[k]]
                w, h = box[2] - box[0], box[3] - box[1]
                if w < 2 or h < 2:
                    continue
                if w * h / (width * height) < self.min_area_ratio:
                    continue
                detections.append(Detection(box.tolist(),
                                            float(scores[idx[k]]),
                                            int(class_id)))
        detections.sort(key=lambda d: -d.score)
        return detections[:self.max_det]


class SamSegmenter:
    """Box-prompted Segment Anything -> COCO polygons."""

    def __init__(self, device: str, model_id: str = "facebook/sam-vit-base"):
        import torch
        from transformers import SamModel, SamProcessor
        self.torch = torch
        self.device = device
        self.processor = SamProcessor.from_pretrained(model_id)
        self.model = SamModel.from_pretrained(model_id).to(device).eval()

    def segment(self, image_rgb: np.ndarray,
                boxes_xyxy: Sequence[Sequence[float]]) -> List[np.ndarray]:
        """Return one binary uint8 mask (H, W) per input box."""
        if not boxes_xyxy:
            return []
        torch = self.torch
        pil = Image.fromarray(image_rgb)
        inputs = self.processor(pil, input_boxes=[[list(b) for b in boxes_xyxy]],
                                return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs, multimask_output=False)
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu())[0]  # (N, 1, H, W) bool
        return [m[0].numpy().astype(np.uint8) for m in masks]


def mask_to_polygons(mask: np.ndarray, epsilon_ratio: float = 0.002,
                     min_points: int = 3) -> List[List[float]]:
    """Convert a binary mask to COCO polygon(s); keeps contours >= 3 pts."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polygons: List[List[float]] = []
    for contour in contours:
        if cv2.contourArea(contour) < 4:
            continue
        eps = epsilon_ratio * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        if len(approx) >= min_points:
            polygons.append([float(v) for v in approx.flatten()])
    return polygons


# --------------------------------------------------------------------------
# Part 3 - COCO JSON writer + validator
# --------------------------------------------------------------------------


class CocoBuilder:
    """Incrementally builds a strictly COCO-compliant dictionary."""

    def __init__(self, classes: Sequence[str], description: str) -> None:
        self.data: Dict[str, Any] = {
            "info": {
                "description": description,
                "version": "1.0",
                "year": datetime.now(timezone.utc).year,
                "date_created": datetime.now(timezone.utc).isoformat(),
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [
                {"id": i + 1, "name": name, "supercategory": "object"}
                for i, name in enumerate(classes)
            ],
        }
        self._next_ann_id = 1

    def add_image(self, file_name: str, width: int, height: int) -> int:
        image_id = len(self.data["images"]) + 1
        self.data["images"].append({
            "id": image_id, "file_name": file_name,
            "width": int(width), "height": int(height),
        })
        return image_id

    def add_annotation(self, image_id: int, class_index: int,
                       box_xyxy: Sequence[float], score: float,
                       polygons: Optional[List[List[float]]] = None,
                       mask_area: Optional[float] = None) -> None:
        x1, y1, x2, y2 = box_xyxy
        width, height = x2 - x1, y2 - y1
        annotation = {
            "id": self._next_ann_id,
            "image_id": image_id,
            "category_id": class_index + 1,
            "bbox": [round(x1, 2), round(y1, 2),   # COCO = [x, y, w, h]
                     round(width, 2), round(height, 2)],
            "area": round(mask_area if mask_area else width * height, 2),
            "iscrowd": 0,
            "segmentation": polygons or [],
            "score": round(float(score), 4),
        }
        self.data["annotations"].append(annotation)
        self._next_ann_id += 1


def validate_coco(coco: Dict[str, Any],
                  image_root: Optional[Path] = None) -> List[str]:
    """Return a list of schema/geometry errors (empty list == valid)."""
    errors: List[str] = []

    def err(message: str) -> None:
        if len(errors) < 200:
            errors.append(message)

    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            err(f"missing or non-list top-level key '{key}'")
    if errors:
        return errors

    images: Dict[int, Dict] = {}
    for img in coco["images"]:
        iid = img.get("id")
        if not isinstance(iid, int) or iid in images:
            err(f"image id invalid or duplicated: {iid!r}")
            continue
        images[iid] = img
        if not isinstance(img.get("file_name"), str):
            err(f"image {iid}: file_name must be a string")
        w, h = img.get("width"), img.get("height")
        if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
            err(f"image {iid}: width/height must be positive ints")
        elif image_root is not None and isinstance(img.get("file_name"), str):
            path = Path(image_root) / img["file_name"]
            if not path.exists():
                err(f"image {iid}: file not found: {path}")
            else:
                with Image.open(path) as handle:
                    if handle.size != (w, h):
                        err(f"image {iid}: size {handle.size} != ({w}, {h})")

    categories: Dict[int, str] = {}
    for cat in coco["categories"]:
        cid = cat.get("id")
        if not isinstance(cid, int) or cid in categories:
            err(f"category id invalid or duplicated: {cid!r}")
            continue
        if not isinstance(cat.get("name"), str) or not cat["name"]:
            err(f"category {cid}: name must be a non-empty string")
        categories[cid] = cat.get("name", "")

    seen_ann: set = set()
    for ann in coco["annotations"]:
        aid = ann.get("id")
        if not isinstance(aid, int) or aid in seen_ann:
            err(f"annotation id invalid or duplicated: {aid!r}")
            continue
        seen_ann.add(aid)
        img = images.get(ann.get("image_id"))
        if img is None:
            err(f"annotation {aid}: unknown image_id {ann.get('image_id')!r}")
            continue
        if ann.get("category_id") not in categories:
            err(f"annotation {aid}: unknown category_id")
        if ann.get("iscrowd") not in (0, 1):
            err(f"annotation {aid}: iscrowd must be 0 or 1")
        bbox = ann.get("bbox")
        if (not isinstance(bbox, list) or len(bbox) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v)
                           for v in bbox)):
            err(f"annotation {aid}: bbox must be 4 finite numbers")
            continue
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            err(f"annotation {aid}: bbox width/height must be > 0")
        tol = 1e-2
        if (x < -tol or y < -tol or x + w > img["width"] + tol
                or y + h > img["height"] + tol):
            err(f"annotation {aid}: bbox outside image bounds")
        area = ann.get("area")
        if not isinstance(area, (int, float)) or area <= 0:
            err(f"annotation {aid}: area must be > 0")
        elif not ann.get("segmentation") and abs(area - w * h) > 0.01 * w * h:
            err(f"annotation {aid}: area != w*h for a bbox-only annotation")
        for poly in ann.get("segmentation") or []:
            if (not isinstance(poly, list) or len(poly) < 6
                    or len(poly) % 2 != 0):
                err(f"annotation {aid}: malformed polygon")
    return errors


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_or_raise(coco: Dict[str, Any], image_root: Optional[Path]) -> None:
    errors = validate_coco(coco, image_root)
    if errors:
        for line in errors[:20]:
            LOGGER.error(line)
        raise ValueError(f"COCO validation failed with {len(errors)} error(s)")
    LOGGER.info("COCO schema validation passed (%d images, %d annotations)",
                len(coco["images"]), len(coco["annotations"]))


# --------------------------------------------------------------------------
# Part 4 - annotation driver
# --------------------------------------------------------------------------


def draw_preview(image_bgr: np.ndarray, detections: Sequence[Detection],
                 classes: Sequence[str]) -> np.ndarray:
    canvas = image_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.box_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(canvas, f"{classes[det.class_index]} {det.score:.2f}",
                    (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 220, 0), 1, cv2.LINE_AA)
    return canvas


def annotate_images(image_dir: Path, out_json: Path, classes: Sequence[str],
                    device: str, with_sam: bool, box_threshold: float,
                    preview_dir: Optional[Path], preview_count: int) -> Dict:
    labeler = GroundingDinoLabeler(classes, device,
                                   box_threshold=box_threshold)
    segmenter = SamSegmenter(device) if with_sam else None
    builder = CocoBuilder(classes, "Auto-labelled by Grounding DINO"
                          + (" + SAM" if with_sam else ""))
    paths = sorted(p for p in image_dir.iterdir()
                   if p.suffix.lower() in IMAGE_EXTENSIONS)
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
    skipped = 0
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            LOGGER.warning("unreadable image skipped: %s", path.name)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        detections = labeler.detect(rgb)
        if not detections:
            skipped += 1
            LOGGER.info("no detections, skipping %s", path.name)
            continue
        if segmenter is not None:
            masks = segmenter.segment(rgb, [d.box_xyxy for d in detections])
            for det, mask in zip(detections, masks):
                det.polygons = mask_to_polygons(mask)
                det.mask_area = float(mask.sum())
        height, width = bgr.shape[:2]
        image_id = builder.add_image(path.name, width, height)
        for det in detections:
            builder.add_annotation(image_id, det.class_index, det.box_xyxy,
                                   det.score, det.polygons, det.mask_area)
        if preview_dir and image_id <= preview_count:
            cv2.imwrite(str(preview_dir / path.name),
                        draw_preview(bgr, detections, classes))
        LOGGER.info("%s -> %d detections", path.name, len(detections))
    LOGGER.info("images without detections (dropped): %d", skipped)
    validate_or_raise(builder.data, image_dir)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(builder.data, indent=2))
    LOGGER.info("COCO annotations written to %s", out_json)
    return builder.data


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["scrape", "annotate",
                                            "validate", "all"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--target", type=int, default=180,
                        help="images to scrape (assignment needs >= 150)")
    parser.add_argument("--min-side", type=int, default=600)
    parser.add_argument("--delay", type=float, default=1.5,
                        help="seconds between requests (be polite)")
    parser.add_argument("--contact", default="your-email@example.com",
                        help="contact e-mail placed in the User-Agent")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--with-sam", action="store_true",
                        help="also produce SAM segmentation polygons")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--device", default=None)
    parser.add_argument("--preview", type=int, default=20,
                        help="number of annotated preview images to save")
    parser.add_argument("--ann", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    image_dir = args.data_dir / "raw" / "images"
    ann_path = args.ann or args.data_dir / "annotations" / "coco.json"

    if args.command in ("scrape", "all"):
        records = scrape_images(image_dir, args.queries, args.target,
                                args.min_side, args.delay, args.contact,
                                headless=not args.headed)
        if len(records) < 150:
            LOGGER.warning("only %d images scraped (< 150 required); add "
                           "queries or raise --target", len(records))
    if args.command in ("annotate", "all"):
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        annotate_images(image_dir, ann_path, args.classes, device,
                        args.with_sam, args.box_threshold,
                        args.data_dir / "annotations" / "preview",
                        args.preview)
    if args.command in ("validate", "all"):
        validate_or_raise(load_json(ann_path), image_dir)


if __name__ == "__main__":
    main()
