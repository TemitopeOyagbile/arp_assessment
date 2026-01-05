from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .artifacts import fetch_to_cache


@dataclass(frozen=True)
class ModelCard:
    key: str
    name: str
    family: str
    uses_node2vec: bool
    artifact_url: str
    artifact_type: str
    metrics_url: str
    threshold_url: Optional[str] = None
    plots: Optional[Dict[str, str]] = None


def load_manifest(project_root: pathlib.Path, manifest_path: pathlib.Path) -> List[ModelCard]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    cards: List[ModelCard] = []
    for m in payload.get("models", []):
        cards.append(
            ModelCard(
                key=m["key"],
                name=m["name"],
                family=m.get("family", ""),
                uses_node2vec=bool(m.get("uses_node2vec", False)),
                artifact_url=m.get("artifact_url", ""),
                artifact_type=m.get("artifact_type", ""),
                metrics_url=m.get("metrics_url", ""),
                threshold_url=m.get("threshold_url"),
                plots=m.get("plots"),
            )
        )
    return cards


def load_metrics(project_root: pathlib.Path, metrics_url: str) -> Dict[str, Any]:
    resolved = fetch_to_cache(project_root, metrics_url).local_path
    return json.loads(resolved.read_text(encoding="utf-8"))


def headline_metrics(metrics: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """
    Normalizes different metrics JSON schemas into common headline metrics.
    """
    out: Dict[str, Optional[float]] = {
        "roc_auc": None,
        "pr_auc": None,
        "f1": None,
        "precision": None,
        "recall": None,
        "accuracy": None,
    }

    # GCN/GAT style
    if isinstance(metrics.get("test_metrics"), dict):
        tm = metrics["test_metrics"]
        out["roc_auc"] = _safe_float(tm.get("roc_auc"))
        out["pr_auc"] = _safe_float(tm.get("pr_auc"))
        # Some runs may only have @K metrics.
        return out

    # XGBoost style
    if "test_roc_auc" in metrics or "test_pr_auc" in metrics:
        out["roc_auc"] = _safe_float(metrics.get("test_roc_auc"))
        out["pr_auc"] = _safe_float(metrics.get("test_pr_auc"))
        best = metrics.get("best_threshold_from_val") or {}
        out["f1"] = _safe_float(best.get("f1"))
        out["precision"] = _safe_float(best.get("precision"))
        out["recall"] = _safe_float(best.get("recall"))
        return out


    # GAT-style (run summary) schema: has test_roc_auc/test_pr_auc plus precision/recall at threshold
    if "test_roc_auc" in metrics and "test_pr_auc" in metrics:
        out["roc_auc"] = _safe_float(metrics.get("test_roc_auc"))
        out["pr_auc"] = _safe_float(metrics.get("test_pr_auc"))

        p = _safe_float(metrics.get("precision_at_threshold"))
        r = _safe_float(metrics.get("recall_at_threshold"))
        if p is None:
            p = _safe_float(metrics.get("val_precision_at_best_f1"))
        if r is None:
            r = _safe_float(metrics.get("val_recall_at_best_f1"))

        out["precision"] = p
        out["recall"] = r

        f1 = _safe_float(metrics.get("val_best_f1"))
        if f1 is None and p is not None and r is not None and (p + r) > 0:
            f1 = 2 * p * r / (p + r)
        out["f1"] = f1
        # accuracy is not consistently tracked in this schema; keep None
        return out

    # Fallback: look for flat keys
    for k in out.keys():
        out[k] = _safe_float(metrics.get(k))
    return out


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def get_plot_path(project_root: pathlib.Path, uri: Optional[str]) -> Optional[pathlib.Path]:
    if not uri:
        return None
    try:
        return fetch_to_cache(project_root, uri).local_path
    except Exception:
        return None
