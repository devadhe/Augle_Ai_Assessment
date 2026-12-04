"""COCO validator + auditor tests on a synthetic dataset (offline)."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import conftest  # noqa: F401
import collect_and_annotate as ca
import dataset as ds
import llm_auditor as aud


def make_dataset(root: Path, n: int = 12):
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    builder = ca.CocoBuilder(["board", "chip", "cap"], "synthetic")
    for i in range(n):
        w, h = int(rng.integers(400, 700)), int(rng.integers(300, 500))
        img = np.full((h, w, 3), 90, np.uint8)
        cv2.imwrite(str(img_dir / f"s{i}.jpg"), img)
        iid = builder.add_image(f"s{i}.jpg", w, h)
        builder.add_annotation(iid, 0, [10, 10, w - 10, h - 10], 0.9)
        builder.add_annotation(iid, 1, [50, 50, 120, 110], 0.8,
                               polygons=[[50, 50, 120, 50, 120, 110, 50, 110]],
                               mask_area=70 * 60)
        if i % 4 == 0:  # a few tiny boxes + rare class
            builder.add_annotation(iid, 2, [200, 200, 204, 203], 0.4)
    return builder.data, img_dir


def test_validator_accepts_and_rejects():
    with tempfile.TemporaryDirectory() as tmp:
        coco, img_dir = make_dataset(Path(tmp))
        assert ca.validate_coco(coco, img_dir) == []
        bad = json.loads(json.dumps(coco))
        bad["annotations"][0]["bbox"] = [-50, 0, 10, 10]
        bad["annotations"][1]["category_id"] = 99
        bad["annotations"][2]["id"] = bad["annotations"][3]["id"]
        errors = ca.validate_coco(bad, img_dir)
        assert len(errors) >= 3


def test_dataset_yields_targets_and_masks():
    with tempfile.TemporaryDirectory() as tmp:
        coco, img_dir = make_dataset(Path(tmp))
        ann = Path(tmp) / "coco.json"
        ann.write_text(json.dumps(coco))
        data = ds.CocoDataset(ann, img_dir, img_size=128, augment=True,
                              return_masks=True, seed=3)
        assert len(data) == 12 and data.num_classes == 3
        a = data[2]
        b = data[2]
        assert np.array_equal(a[1]["boxes"], b[1]["boxes"])  # deterministic
        data.set_epoch(1)
        assert a[0].shape == (3, 128, 128)
        assert len(a[1]["boxes"]) == len(a[1]["labels"]) == len(a[1]["masks"]) >= 1
        assert (a[1]["boxes"] >= 0).all() and (a[1]["boxes"] <= 128).all()


def test_auditor_tools_and_agent_with_mock():
    with tempfile.TemporaryDirectory() as tmp:
        coco, _ = make_dataset(Path(tmp))
        metrics = [{"epoch": e, "train_loss": 1.0 / e, "val_loss": 0.5 + (0.02 * e if e > 4 else 0.1 / e),
                    "val_iou": 0.4} for e in range(1, 13)]
        tools = aud.AuditTools(coco, metrics)
        small = tools.find_small_boxes()
        assert small["flagged_count"] == 3 and "cap" in small["flagged_by_class"]
        bal = tools.class_balance()
        assert bal["minority_class"] == "cap" and bal["imbalance_ratio_max_over_min"] == 4.0
        assert tools.bbox_area_stats("chip")["count"] == 12
        assert "error" in tools.bbox_area_stats("nope")
        assert tools.training_health()["best_epoch"] == 4
        assert "error" in tools.call("missing", {})

        chunks = aud.build_dataset_chunks(coco) + aud.build_metrics_chunks(metrics)
        emb = aud.HashingEmbedder()
        store = aud.NumpyVectorStore()
        store.add(chunks, emb.embed([c.text for c in chunks]))
        agent = aud.DataAuditorAgent(store, emb, tools, aud.MockLLM(), top_k=3)
        r1 = agent.ask("Are there suspiciously small bounding boxes?")
        r2 = agent.ask("Is the dataset class balanced?")
        assert r1.tool_calls[0]["tool"] == "find_small_boxes"
        assert r2.tool_calls[0]["tool"] == "class_balance"
        assert r1.retrieved and r1.answer
