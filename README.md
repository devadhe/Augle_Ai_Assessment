# Automated Curation, Vision Training & LLM Data Auditing

End-to-end pipeline: **scrape → zero-shot auto-label → COCO → custom PyTorch CNN → agentic RAG auditor**.
Target category: **circuit boards** (classes: `circuit board`, `integrated circuit chip`, `capacitor`, `connector`).

```
collect_and_annotate.py   Phase 1  Playwright scraper, Grounding DINO (+SAM) labels, COCO writer + validator
dataset.py                Phase 1/2 COCO parser, OpenCV geometry pipeline, PyTorch Dataset/DataLoader
train.py                  Phase 2  custom CNN, loss, scheduler, early stopping, TensorBoard / W&B
llm_auditor.py            Phase 3  chunk -> embed -> vector store -> RAG + tool calling, demo queries
tests/                    offline unit tests (geometry, COCO validator, auditor tools)
```

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env        # add LLM_API_KEY (never commit .env)
```

## 2. Run the pipeline

```bash
# Phase 1 - scrape >=150 images, auto-label, validate COCO
python collect_and_annotate.py scrape   --target 180 --contact you@example.com
python collect_and_annotate.py annotate --with-sam          # boxes + SAM polygons
python collect_and_annotate.py validate

python dataset.py --selftest                                # box/mask consistency check
python dataset.py --out data/debug_aug                      # eyeball augmented samples

# Phase 2 - train (TensorBoard by default; --tracker wandb also supported)
python train.py --run-dir runs/exp1
tensorboard --logdir runs/exp1/tb

# Phase 3 - audit
python llm_auditor.py --demo                                # real LLM from .env
python llm_auditor.py --chat                                # interactive
```

Offline / no API key: `python llm_auditor.py --demo --mock-llm --embedder hash --store numpy`
(the mock LLM only routes keywords to tools; use a real model for the final demo).

Tests: `python tests/run_all.py` (or `pytest tests/`).

## 3. Design notes

### Phase 1 - data engineering
* **Scraping**: Playwright drives Chromium over Wikimedia Commons search (permissive licences, polite delay,
  descriptive User-Agent). Each file page is opened to resolve the full-resolution URL; downloads are
  de-duplicated by SHA-1 *and* a perceptual hash, filtered by minimum side length, and provenance is stored in
  `data/raw/metadata.json`.
* **Auto-labelling**: Grounding DINO (`grounding-dino-tiny`) with a text prompt built from the class list;
  free-text phrases are mapped back to class ids, followed by per-class NMS and size filters. SAM (`--with-sam`)
  turns each box into a polygon mask.
* **COCO**: `bbox = [x, y, w, h]`, `area`, `iscrowd`, polygon `segmentation`, 1-based ids.
  `validate_coco` checks keys, unique ids, referential integrity, bbox inside image, `area ≈ w·h`, polygon
  sanity and that file sizes match the JSON. Annotation aborts if validation fails.
* **Geometry** (`dataset.py`): resize (letterbox) and affine augmentation (rotate, scale, shear, translate, flip)
  are **3×3 matrices in edge coordinates**. One matrix drives the image (`warpAffine`, bilinear), masks
  (nearest neighbour) and boxes (all four corners → min/max, then clip). A half-pixel conjugation converts to
  OpenCV’s pixel-centre convention. Boxes keeping <25% of their area are dropped; images are re-sampled
  up to 8 times so every sample keeps ≥1 box. Randomness derives from `(seed, epoch, index)`.
  `python dataset.py --selftest` warps a rectangle mask and its box through 300 random transforms:
  max disagreement ≈ 1.7 px (the rasterisation tolerance).

### Phase 2 - model and training
**Task.** Full detection from scratch on ~150 images is not realistic, so the model solves
*dominant-object box regression + multi-label class presence* from the same COCO labels:
box head → largest visible object `(cx, cy, w, h)` ∈ [0,1]; presence head → which classes are visible.

**Architecture (`DetectorCNN`, ≈ 5.7 M parameters (computed by hand; train.py logs the exact count), no pre-built backbone)**

| Decision | Choice | Why |
|---|---|---|
| Stem | 5×5 conv, stride 2 | Larger receptive field on the raw 3-channel input, cheap downsampling |
| Body | 4 stages × 2 residual blocks (64→128→256→256), 3×3 kernels | Stacked 3×3 convs give large receptive fields with few parameters; depth kept modest to avoid overfitting a small dataset |
| Skip connections | Identity, or 1×1 projection on stride/width change | Stabilises gradients, lets the net behave shallow early in training |
| Total stride | 32 (256 → 8×8) | Fine enough to localise, small enough to train on CPU/laptop GPU |
| Head | 1×1 reduce → **flatten** → MLP(256) → box / presence | Global average pooling would throw away *where* things are, which regression needs |
| Regularisation | BatchNorm, Dropout 0.3, weight decay, augmentation | Small-data regime |
| Init | Kaiming (conv), Xavier (linear) | Matches ReLU nets |

**Loss (custom)**: `5·SmoothL1(cxcywh) + 2·(1 − GIoU) + 1·BCE(presence)` with `pos_weight` from training class
frequencies. GIoU is implemented by hand, so gradients flow even when boxes do not overlap.

**Loop (manual)**: seeded everywhere, `model.train()/eval()`, `zero_grad(set_to_none=True)`, backward,
gradient clipping, per-batch **warm-up + cosine LR schedule**, targets/inputs/loss-buffers moved to the same device,
optional AMP, **early stopping** on validation loss with best-weight restore.
**Tracking**: TensorBoard or W&B receive every scalar plus two image grids per epoch - *augmented training
samples with GT boxes* and *validation predictions (red) vs. GT (green)*. The epoch log is also written to
`runs/exp1/metrics_log.jsonl` for Phase 3.

### Phase 3 - agentic RAG auditor
* **Ingestion/chunking**: dataset summary chunk, one chunk per category (counts, area stats), per-image
  annotation chunks (10 images each), training summary chunk and 5-epoch metric windows.
* **Embedding/store**: `sentence-transformers/all-MiniLM-L6-v2` → ChromaDB (cosine). A NumPy store and a hashing
  embedder exist for offline tests.
* **Query**: top-k chunks are injected as `[C1]…[Ck]`; the system prompt forces grounding and citations.
* **Tools (JSON function calling, OpenAI-compatible)**: `find_small_boxes`, `class_balance`, `bbox_area_stats`,
  `training_health`. All numbers come from deterministic Python, never from the LLM.

## 4. Sample outputs

### 4.1 Verified in a smoke test (synthetic data, mock LLM)
These ran in the development sandbox (no network, so no real scraping/training there). They check the plumbing,
**not** model quality.

```
$ python tests/run_all.py     -> 10 passed
selftest OK: max |box - mask_box| = 1.54px over 150 random affine transforms

$ python llm_auditor.py --demo --mock-llm --embedder hash --store numpy
Q: Are there suspiciously small bounding boxes ...?
  TOOL CALL -> find_small_boxes({})
  TOOL RESULT: {"total_annotations": 27, "flagged_count": 3, "flagged_percent": 11.11, "flagged_by_class": {"cap": 3}, ...}
Q: Is the dataset class-balanced? ...
  TOOL CALL -> class_balance({})
  TOOL RESULT: {"counts": {"board": 12, "chip": 12, "cap": 3}, "imbalance_ratio_max_over_min": 4.0, ...}
Q: What does the area distribution look like ...?
  TOOL CALL -> bbox_area_stats({})
Q: How is training going ...?
  TOOL CALL -> training_health({})
```

### 4.2 Real end-to-end run  *(paste your own logs here before submitting)*
```
<collect_and_annotate.py output: images scraped, validation passed, #annotations>
<train.py log: per-epoch lines, early-stopping message, summary.json>
<llm_auditor.py --demo transcript from runs/demo_transcript.json>
```

## 5. Limitations (be upfront)
* Labels are zero-shot, so noisy; inspect `data/annotations/preview/` before trusting metrics.
* The model predicts one dominant box + class presence, not a full detector; extending to a YOLO-style grid head
  is the natural next step.
* Wikimedia Commons images carry individual licences (see `metadata.json`); do not redistribute the dataset.
