"""Phase 3: agentic RAG auditor over the COCO annotations + training log.

Pipeline: ingest -> chunk -> embed -> vector store -> retrieve -> LLM with
tool calling (deterministic Python tools compute every number).

    python llm_auditor.py --demo                      # real LLM (see .env)
    python llm_auditor.py --demo --mock-llm --embedder hash --store numpy
    python llm_auditor.py --ask "Are there tiny boxes?"
    python llm_auditor.py --chat

Any OpenAI-compatible endpoint works (OpenAI, Ollama, Groq, vLLM ...):
set ``LLM_API_KEY``, ``LLM_MODEL`` and optionally ``LLM_BASE_URL``.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import statistics
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

LOGGER = logging.getLogger("llm_auditor")


# --------------------------------------------------------------------------
# Ingestion + chunking
# --------------------------------------------------------------------------


@dataclass
class Chunk:
    chunk_id: str
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_metrics(path: Optional[Path]) -> List[Dict[str, Any]]:
    """Read the JSONL epoch log written by ``train.py``."""
    if path is None or not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]


def _area_stats(values: Sequence[float]) -> str:
    if not values:
        return "n/a"
    return (f"mean={statistics.mean(values):.0f}, "
            f"median={statistics.median(values):.0f}, "
            f"min={min(values):.0f}, max={max(values):.0f}")


def build_dataset_chunks(coco: Dict[str, Any],
                         images_per_chunk: int = 10) -> List[Chunk]:
    """Summary chunk + one chunk per category + per-image annotation chunks."""
    images = {i["id"]: i for i in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    anns = coco["annotations"]
    chunks: List[Chunk] = []

    widths = [i["width"] for i in images.values()]
    heights = [i["height"] for i in images.values()]
    chunks.append(Chunk(
        "dataset-summary",
        f"DATASET SUMMARY: {len(images)} images, {len(anns)} annotations, "
        f"{len(cats)} categories ({', '.join(cats.values())}). "
        f"Average {len(anns) / max(1, len(images)):.2f} annotations per image. "
        f"Image width range {min(widths, default=0)}-{max(widths, default=0)} px, "
        f"height range {min(heights, default=0)}-{max(heights, default=0)} px. "
        f"Annotation format: COCO, bbox=[x, y, w, h].",
        {"type": "summary"}))

    for cid, name in cats.items():
        items = [a for a in anns if a["category_id"] == cid]
        areas = [a["bbox"][2] * a["bbox"][3] for a in items]
        share = 100 * len(items) / max(1, len(anns))
        chunks.append(Chunk(
            f"category-{cid}",
            f"CATEGORY '{name}' (id {cid}): {len(items)} annotations "
            f"({share:.1f}% of all). Box area in px^2: {_area_stats(areas)}.",
            {"type": "category", "category": name}))

    by_image: Dict[int, List[Dict]] = {}
    for ann in anns:
        by_image.setdefault(ann["image_id"], []).append(ann)
    ids = sorted(images)
    for start in range(0, len(ids), images_per_chunk):
        lines = []
        for iid in ids[start:start + images_per_chunk]:
            img = images[iid]
            boxes = "; ".join(
                f"{cats[a['category_id']]} bbox=[{a['bbox'][0]:.0f},"
                f"{a['bbox'][1]:.0f},{a['bbox'][2]:.0f},{a['bbox'][3]:.0f}] "
                f"area={a['bbox'][2] * a['bbox'][3]:.0f}"
                for a in by_image.get(iid, []))
            lines.append(f"image {iid} ({img['file_name']}, "
                         f"{img['width']}x{img['height']}): "
                         f"{boxes or 'no annotations'}")
        chunks.append(Chunk(f"images-{ids[start]}-{ids[min(start + images_per_chunk, len(ids)) - 1]}",
                            "ANNOTATIONS\n" + "\n".join(lines),
                            {"type": "annotations", "first_image": ids[start]}))
    return chunks


def build_metrics_chunks(records: List[Dict[str, Any]],
                         epochs_per_chunk: int = 5) -> List[Chunk]:
    """Trend summary chunk + windows of per-epoch metric lines."""
    if not records:
        return []
    chunks: List[Chunk] = []
    best = min(records, key=lambda r: r.get("val_loss", float("inf")))
    last = records[-1]
    chunks.append(Chunk(
        "training-summary",
        f"TRAINING SUMMARY: {len(records)} epochs logged. Best validation "
        f"loss {best.get('val_loss', float('nan')):.4f} at epoch "
        f"{best['epoch']}. Final epoch {last['epoch']}: train_loss "
        f"{last.get('train_loss', float('nan')):.4f}, val_loss "
        f"{last.get('val_loss', float('nan')):.4f}, val_iou "
        f"{last.get('val_iou', float('nan')):.3f}.",
        {"type": "training_summary"}))
    for start in range(0, len(records), epochs_per_chunk):
        window = records[start:start + epochs_per_chunk]
        lines = ["TRAINING LOG"] + [
            "epoch {epoch}: ".format(**r) + ", ".join(
                f"{k}={v:.4f}" for k, v in r.items() if k != "epoch"
                and isinstance(v, (int, float)))
            for r in window]
        chunks.append(Chunk(f"metrics-{window[0]['epoch']}-{window[-1]['epoch']}",
                            "\n".join(lines),
                            {"type": "metrics", "first_epoch": window[0]["epoch"]}))
    return chunks


# --------------------------------------------------------------------------
# Embedders + vector stores
# --------------------------------------------------------------------------


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32)


class HashingEmbedder:
    """Dependency-free bag-of-words embedder for offline tests / CI only."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9']+", text.lower()):
                h = zlib.crc32(token.encode())
                out[row, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class NumpyVectorStore:
    """Exact cosine-similarity store (embeddings are L2-normalised)."""

    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        self.chunks.extend(chunks)
        self.matrix = (embeddings if self.matrix.size == 0
                       else np.vstack([self.matrix, embeddings]))

    def query(self, embedding: np.ndarray, k: int) -> List[Dict[str, Any]]:
        scores = self.matrix @ embedding
        top = np.argsort(-scores)[:k]
        return [{"chunk": self.chunks[i], "score": float(scores[i])}
                for i in top]


class ChromaVectorStore:
    """ChromaDB persistent collection using pre-computed embeddings."""

    def __init__(self, path: Path, name: str = "audit") -> None:
        import chromadb
        self.client = chromadb.PersistentClient(path=str(path))
        try:
            self.client.delete_collection(name)  # rebuild from scratch
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name, metadata={"hnsw:space": "cosine"})
        self.lookup: Dict[str, Chunk] = {}

    def add(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        self.lookup.update({c.chunk_id: c for c in chunks})
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.meta for c in chunks],
            embeddings=embeddings.tolist())

    def query(self, embedding: np.ndarray, k: int) -> List[Dict[str, Any]]:
        res = self.collection.query(query_embeddings=[embedding.tolist()],
                                    n_results=k)
        return [{"chunk": self.lookup[cid], "score": 1.0 - dist}
                for cid, dist in zip(res["ids"][0], res["distances"][0])]


# --------------------------------------------------------------------------
# Tools (all numbers come from here, never from the LLM)
# --------------------------------------------------------------------------


class AuditTools:
    """Deterministic analytics over the COCO JSON and the training log."""

    def __init__(self, coco: Dict[str, Any],
                 metrics: Optional[List[Dict[str, Any]]] = None) -> None:
        self.images = {i["id"]: i for i in coco["images"]}
        self.cats = {c["id"]: c["name"] for c in coco["categories"]}
        self.anns = coco["annotations"]
        self.metrics = metrics or []
        self.registry: Dict[str, Callable[..., Dict[str, Any]]] = {
            "find_small_boxes": self.find_small_boxes,
            "class_balance": self.class_balance,
            "bbox_area_stats": self.bbox_area_stats,
            "training_health": self.training_health,
        }

    # -- helpers ----------------------------------------------------------
    def _area_ratio(self, ann: Dict[str, Any]) -> float:
        img = self.images[ann["image_id"]]
        return ann["bbox"][2] * ann["bbox"][3] / (img["width"] * img["height"])

    # -- tools ------------------------------------------------------------
    def find_small_boxes(self, min_area_ratio: float = 0.001,
                         min_side_px: float = 8.0,
                         max_examples: int = 10) -> Dict[str, Any]:
        """Flag boxes whose area share or side length is suspiciously small."""
        flagged = []
        for ann in self.anns:
            _, _, w, h = ann["bbox"]
            ratio = self._area_ratio(ann)
            if ratio < min_area_ratio or min(w, h) < min_side_px:
                flagged.append((ratio, ann))
        flagged.sort(key=lambda item: item[0])
        per_class: Dict[str, int] = {}
        for _, ann in flagged:
            name = self.cats[ann["category_id"]]
            per_class[name] = per_class.get(name, 0) + 1
        return {
            "criteria": {"min_area_ratio": min_area_ratio,
                         "min_side_px": min_side_px},
            "total_annotations": len(self.anns),
            "flagged_count": len(flagged),
            "flagged_percent": round(100 * len(flagged) / max(1, len(self.anns)), 2),
            "flagged_by_class": per_class,
            "smallest_examples": [{
                "annotation_id": a["id"],
                "image": self.images[a["image_id"]]["file_name"],
                "class": self.cats[a["category_id"]],
                "bbox_xywh": [round(v, 1) for v in a["bbox"]],
                "area_ratio": round(r, 6)} for r, a in flagged[:max_examples]],
        }

    def class_balance(self) -> Dict[str, Any]:
        """Per-class counts, imbalance ratio and normalised entropy."""
        counts = {name: 0 for name in self.cats.values()}
        for ann in self.anns:
            counts[self.cats[ann["category_id"]]] += 1
        total = sum(counts.values())
        probs = np.array([c / total for c in counts.values() if c > 0]) \
            if total else np.array([])
        entropy = float(-(probs * np.log(probs)).sum() / np.log(len(counts))) \
            if len(counts) > 1 and total else 0.0
        nonzero = [c for c in counts.values() if c > 0]
        ratio = (max(nonzero) / min(nonzero)) if nonzero else float("inf")
        if any(c == 0 for c in counts.values()):
            verdict = "severe: at least one class has zero annotations"
        elif ratio >= 10:
            verdict = "severe imbalance"
        elif ratio >= 3:
            verdict = "moderate imbalance"
        else:
            verdict = "roughly balanced"
        return {
            "counts": counts,
            "shares_percent": {k: round(100 * v / total, 1) if total else 0.0
                               for k, v in counts.items()},
            "majority_class": max(counts, key=counts.get),
            "minority_class": min(counts, key=counts.get),
            "imbalance_ratio_max_over_min": round(ratio, 2),
            "normalized_entropy": round(entropy, 3),
            "verdict": verdict,
        }

    def bbox_area_stats(self, category: Optional[str] = None) -> Dict[str, Any]:
        """Area statistics (px^2 and image-share) with IQR outlier count."""
        if category and category not in self.cats.values():
            return {"error": f"unknown category '{category}'",
                    "available": list(self.cats.values())}
        sel = [a for a in self.anns
               if not category or self.cats[a["category_id"]] == category]
        if not sel:
            return {"category": category, "count": 0}
        areas = np.array([a["bbox"][2] * a["bbox"][3] for a in sel])
        ratios = np.array([self._area_ratio(a) for a in sel])
        q1, q3 = np.percentile(areas, [25, 75])
        iqr = q3 - q1
        outliers = int(((areas < q1 - 1.5 * iqr) | (areas > q3 + 1.5 * iqr)).sum())
        pct = np.percentile(areas, [5, 25, 50, 75, 95])
        return {
            "category": category or "all", "count": len(sel),
            "area_px2": {"mean": round(float(areas.mean()), 1),
                         "min": round(float(areas.min()), 1),
                         "max": round(float(areas.max()), 1),
                         "p5_p25_p50_p75_p95": [round(float(v), 1) for v in pct]},
            "area_ratio": {"mean": round(float(ratios.mean()), 4),
                           "median": round(float(np.median(ratios)), 4)},
            "iqr_outlier_count": outliers,
        }

    def training_health(self) -> Dict[str, Any]:
        """Overfitting / plateau diagnostics from the epoch log."""
        if not self.metrics:
            return {"error": "no training metrics were loaded"}
        val = [r["val_loss"] for r in self.metrics]
        train = [r["train_loss"] for r in self.metrics]
        best = int(np.argmin(val))
        gap = val[-1] - train[-1]
        recent = val[-5:]
        plateau = len(recent) == 5 and (max(recent) - min(recent)) < 0.01 * max(abs(v) for v in recent)
        return {
            "epochs_logged": len(self.metrics),
            "best_epoch": self.metrics[best]["epoch"],
            "best_val_loss": round(val[best], 4),
            "final_train_loss": round(train[-1], 4),
            "final_val_loss": round(val[-1], 4),
            "generalisation_gap_val_minus_train": round(gap, 4),
            "final_val_iou": round(self.metrics[-1].get("val_iou", float("nan")), 4),
            "val_loss_rising_since_best": val[-1] > val[best] + 1e-4 and best < len(val) - 1,
            "val_loss_plateau_last5": bool(plateau),
            "likely_overfitting": bool(gap > 0.5 * max(val[-1], 1e-9)
                                       and best < len(val) - 3),
        }

    def call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        func = self.registry.get(name)
        if func is None:
            return {"error": f"unknown tool '{name}'",
                    "available": list(self.registry)}
        try:
            return func(**arguments)
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}


def tool_schemas() -> List[Dict[str, Any]]:
    def fn(name: str, desc: str, props: Dict[str, Any]) -> Dict[str, Any]:
        return {"type": "function", "function": {
            "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props}}}
    return [
        fn("find_small_boxes",
           "Parse the COCO JSON, compute every bbox area and list suspiciously "
           "small boxes (tiny area share of the image or tiny side length).",
           {"min_area_ratio": {"type": "number",
                               "description": "flag boxes covering less than this fraction of the image (default 0.001)"},
            "min_side_px": {"type": "number",
                            "description": "flag boxes with a side shorter than this (default 8)"},
            "max_examples": {"type": "integer"}}),
        fn("class_balance",
           "Count annotations per class and report imbalance ratio, entropy "
           "and a verdict.", {}),
        fn("bbox_area_stats",
           "Area statistics (mean, percentiles, IQR outliers) overall or for "
           "one category.",
           {"category": {"type": "string",
                         "description": "category name; omit for all"}}),
        fn("training_health",
           "Analyse the training log: best epoch, generalisation gap, "
           "overfitting and plateau flags.", {}),
    ]


# --------------------------------------------------------------------------
# LLM clients (OpenAI-compatible + an offline mock)
# --------------------------------------------------------------------------


class OpenAICompatLLM:
    """Chat-completions client with tool calling (OpenAI, Ollama, Groq...)."""

    def __init__(self, model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None) -> None:
        from openai import OpenAI
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.client = OpenAI(
            base_url=base_url or os.environ.get("LLM_BASE_URL") or None,
            api_key=api_key or os.environ.get("LLM_API_KEY", "not-needed"))

    def chat(self, messages: List[Dict[str, Any]],
             tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools,
            tool_choice="auto", temperature=0)
        msg = response.choices[0].message
        out: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            out["tool_calls"] = [{
                "id": call.id, "type": "function",
                "function": {"name": call.function.name,
                             "arguments": call.function.arguments}}
                for call in msg.tool_calls]
        return out


class MockLLM:
    """Keyword-routing stand-in so the pipeline runs without an API key.

    It *only* exercises the tool-calling plumbing; answers are templated.
    Use a real model for the final demo.
    """

    ROUTES = [
        (r"small|tiny|suspicious|noise", "find_small_boxes", {}),
        (r"area|size|statistic|outlier", "bbox_area_stats", {}),
        (r"balanc|imbalanc|distribution|under-?represent|class", "class_balance", {}),
        (r"overfit|loss|epoch|train|metric|converge", "training_health", {}),
    ]

    def chat(self, messages: List[Dict[str, Any]],
             tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        if messages[-1]["role"] == "user":
            question = messages[-1]["content"].split("QUESTION:")[-1].lower()
            for pattern, tool, args in self.ROUTES:
                if re.search(pattern, question):
                    arguments = dict(args)
                    cat = re.search(r"'([^']+)'|\"([^\"]+)\"", question)
                    if tool == "bbox_area_stats" and cat:
                        arguments["category"] = cat.group(1) or cat.group(2)
                    return {"role": "assistant", "content": "", "tool_calls": [{
                        "id": f"mock-{tool}", "type": "function",
                        "function": {"name": tool,
                                     "arguments": json.dumps(arguments)}}]}
            return {"role": "assistant",
                    "content": "[mock-llm] Answering from retrieved context only "
                               "(see the cited chunks)."}
        results = []
        for m in reversed(messages):
            if m["role"] == "tool":
                results.append(m["content"])
            elif m["role"] == "assistant":
                break
        return {"role": "assistant",
                "content": "[mock-llm] Tool output summary: "
                           + " | ".join(reversed(results))[:1500]}


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a meticulous data auditor for an object-detection dataset "
    "(COCO format) and its training run. Ground every statement in the "
    "retrieved context chunks (cite them as [C1], [C2], ...). For any "
    "number about areas, counts, imbalance or training health you MUST call "
    "the provided tools rather than estimating. Never invent values. If the "
    "evidence is insufficient, say so. Finish with a short, actionable "
    "recommendation.")


@dataclass
class AuditResult:
    question: str
    answer: str
    retrieved: List[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]


class DataAuditorAgent:
    def __init__(self, store: Any, embedder: Any, tools: AuditTools,
                 llm: Any, top_k: int = 4, max_steps: int = 5) -> None:
        self.store, self.embedder, self.tools = store, embedder, tools
        self.llm, self.top_k, self.max_steps = llm, top_k, max_steps
        self.schemas = tool_schemas()

    def retrieve(self, question: str) -> List[Dict[str, Any]]:
        return self.store.query(self.embedder.embed([question])[0], self.top_k)

    def ask(self, question: str) -> AuditResult:
        hits = self.retrieve(question)
        context = "\n\n".join(
            f"[C{i}] (score {h['score']:.2f}, id {h['chunk'].chunk_id})\n"
            f"{h['chunk'].text}" for i, h in enumerate(hits, 1))
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                f"RETRIEVED CONTEXT:\n{context}\n\nQUESTION: {question}"}]
        calls: List[Dict[str, Any]] = []
        answer = ""
        for _ in range(self.max_steps):
            reply = self.llm.chat(messages, self.schemas)
            messages.append(reply)
            if not reply.get("tool_calls"):
                answer = reply["content"]
                break
            for call in reply["tool_calls"]:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.tools.call(name, args)
                calls.append({"tool": name, "arguments": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(result)})
        else:
            answer = "Stopped: tool-call step limit reached."
        return AuditResult(question, answer, hits, calls)


# --------------------------------------------------------------------------
# Wiring, demo and CLI
# --------------------------------------------------------------------------

DEMO_QUESTIONS = [
    "Are there suspiciously small bounding boxes in the dataset, and which "
    "classes do they belong to?",
    "Is the dataset class-balanced? Which class is under-represented?",
    "What does the area distribution look like overall, and are there outliers?",
    "How is training going - is the model overfitting or has it plateaued?",
]


def build_agent(args: argparse.Namespace) -> DataAuditorAgent:
    coco = load_json(args.ann)
    metrics = load_metrics(args.metrics)
    chunks = build_dataset_chunks(coco) + build_metrics_chunks(metrics)
    LOGGER.info("built %d chunks (%d metric records)", len(chunks), len(metrics))
    embedder = (HashingEmbedder() if args.embedder == "hash"
                else SentenceTransformerEmbedder())
    store = (NumpyVectorStore() if args.store == "numpy"
             else ChromaVectorStore(args.store_dir))
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    llm = MockLLM() if args.mock_llm else OpenAICompatLLM()
    return DataAuditorAgent(store, embedder, AuditTools(coco, metrics), llm,
                            top_k=args.top_k)


def print_result(result: AuditResult) -> None:
    print("=" * 78)
    print(f"Q: {result.question}")
    print("-" * 78)
    for i, hit in enumerate(result.retrieved, 1):
        print(f"  retrieved [C{i}] {hit['chunk'].chunk_id} (score {hit['score']:.2f})")
    for call in result.tool_calls:
        print(f"  TOOL CALL -> {call['tool']}({json.dumps(call['arguments'])})")
        print("  TOOL RESULT:", json.dumps(call["result"])[:700])
    print("-" * 78)
    print("A:", result.answer, "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ann", type=Path, default=Path("data/annotations/coco.json"))
    p.add_argument("--metrics", type=Path, default=Path("runs/exp1/metrics_log.jsonl"))
    p.add_argument("--store", choices=["chroma", "numpy"], default="chroma")
    p.add_argument("--store-dir", type=Path, default=Path("runs/chroma"))
    p.add_argument("--embedder", choices=["st", "hash"], default="st")
    p.add_argument("--mock-llm", action="store_true")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--ask", type=str, default=None)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--transcript", type=Path,
                   default=Path("runs/demo_transcript.json"))
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    args = parse_args()
    agent = build_agent(args)
    if args.ask:
        print_result(agent.ask(args.ask))
    if args.demo:
        results = [agent.ask(q) for q in DEMO_QUESTIONS]
        for result in results:
            print_result(result)
        args.transcript.parent.mkdir(parents=True, exist_ok=True)
        args.transcript.write_text(json.dumps([{
            "question": r.question, "answer": r.answer,
            "retrieved": [h["chunk"].chunk_id for h in r.retrieved],
            "tool_calls": r.tool_calls} for r in results], indent=2))
        LOGGER.info("transcript saved to %s", args.transcript)
    if args.chat:
        while True:
            try:
                question = input("audit> ").strip()
            except EOFError:
                break
            if question in {"", "exit", "quit"}:
                break
            print_result(agent.ask(question))


if __name__ == "__main__":
    main()
