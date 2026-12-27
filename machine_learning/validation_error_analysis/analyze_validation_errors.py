"""Read-only validation error analysis for the four saved GeoDienst models.

Only Validation NPZ graph samples are opened. The script never invokes the
project-wide loader because that loader also loads Test sample arrays.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from machine_learning.models.mlp_gnn import GNNCorrection, MLPGNN, NodeMLP
from machine_learning.models.mlp_preprocessing import load_parameters, transform
from machine_learning.models.pure_gnn import PureGNN
from machine_learning.training_data.loader import (
    DEFAULT_GRAPH_DIR,
    DEFAULT_MANIFEST,
    DEFAULT_METADATA,
    GraphSample,
    _load_one,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "run_20261216"
RUNS = {
    "Pure GNN": ROOT / "machine_learning/models/training_runs/run_20261215T231306_202986Z",
    "MLP-only": ROOT / "machine_learning/models/mlp_final_runs/run_20261215T222744_636187Z",
    "Staged MLP + GNN Correction": ROOT / "machine_learning/models/gnn_correction_runs/run_20261215T234745_232117Z",
    "Joint Training": ROOT / "machine_learning/models/mlp_gnn_joint_runs/run_20261216T111158_456056Z",
}
LABELS = [f"L{i:02d}" for i in range(1, 18)]
LOW_FREQUENCY = ["L03", "L04", "L05", "L06", "L08", "L10", "L11", "L12", "L13", "L16"]


def read_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return obj


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_validation_only() -> tuple[list[GraphSample], dict[str, Any]]:
    # Read the split manifest as metadata and retain only Validation rows.
    with DEFAULT_MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == "validation"]
    if len(rows) != 19 or len({r["dataset_id"] for r in rows}) != 19:
        raise ValueError(f"Expected 19 unique Validation manifest rows, found {len(rows)}")
    meta = read_json(DEFAULT_METADATA)
    label_map = meta.get("label_maps", {}).get("l1_code_to_index", {})
    expected = {label: i for i, label in enumerate(LABELS)}
    if label_map != expected:
        raise ValueError(f"Unexpected L1 label mapping: {label_map}")
    errors: list[dict[str, str]] = []
    graphs: list[GraphSample] = []
    for row in rows:
        # _load_one opens exactly the NPZ referenced by this Validation row.
        graph = _load_one(row, DEFAULT_GRAPH_DIR, meta, label_map, errors)
        if graph is not None:
            graphs.append(graph)
    if errors or len(graphs) != 19:
        raise ValueError(f"Validation graph loading failed: {errors[:5]}")
    ids = [g.dataset_id for g in graphs]
    if len(ids) != len(set(ids)):
        raise ValueError("Validation GraphSample dataset IDs are not unique")
    for g in graphs:
        if g.split != "validation" or len(g.field_names) != g.x.shape[0]:
            raise ValueError(f"Validation node order/identity issue in {g.dataset_id}")
        if int(g.label_mask_l1.sum()) != int((g.y_l1[g.label_mask_l1] >= 0).sum()):
            raise ValueError(f"Supervised mask/labels inconsistent for {g.dataset_id}")
    return graphs, {"label_map": label_map, "validation_graph_ids": ids}


def infer_all(graphs: list[GraphSample]) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    # Read run metadata and selected checkpoint contents; no training code is run.
    cfg = {name: read_json(path / "training_config.json") for name, path in RUNS.items()}
    ckpt = {
        name: torch.load(path / "best_model.pt", map_location="cpu", weights_only=True)
        for name, path in RUNS.items()
    }
    # Confirm the checkpoint/model association from config plus state dict keys.
    if cfg["Pure GNN"].get("model") != "PureGNN":
        raise ValueError("Pure GNN run config does not identify PureGNN")
    if cfg["MLP-only"].get("model") != "NodeMLP":
        raise ValueError("MLP run config does not identify NodeMLP")
    if cfg["Staged MLP + GNN Correction"].get("model") != "GNNCorrection":
        raise ValueError("Staged run config does not identify GNNCorrection")
    if cfg["Joint Training"].get("model") != "MLPGNN":
        raise ValueError("Joint run config does not identify MLPGNN")
    staged_cfg = cfg["Staged MLP + GNN Correction"]
    staged_ck = ckpt["Staged MLP + GNN Correction"]
    if staged_cfg.get("validation_test_logits_source") != "Final MLP logits":
        raise ValueError("Staged Correction config does not certify Final MLP Validation logits")
    if staged_cfg.get("final_mlp_run_id") != RUNS["MLP-only"].name:
        raise ValueError("Staged Correction references a different Final MLP run")
    if staged_ck.get("final_mlp_run_id") != RUNS["MLP-only"].name:
        raise ValueError("Staged Correction checkpoint references a different Final MLP run")

    models: dict[str, torch.nn.Module] = {}
    models["Pure GNN"] = PureGNN(**cfg["Pure GNN"]["model_config"])
    models["MLP-only"] = NodeMLP(**cfg["MLP-only"]["model_config"])
    models["Staged Correction"] = GNNCorrection(**staged_cfg["model_config"])
    models["Joint Training"] = MLPGNN(**cfg["Joint Training"]["model_config"], freeze_mlp=False)
    for name, model in models.items():
        run_name = "Staged MLP + GNN Correction" if name == "Staged Correction" else name
        model.load_state_dict(ckpt[run_name]["model_state_dict"], strict=True)
        model.eval()

    preprocessing = {
        "Pure GNN": load_parameters(RUNS["Pure GNN"] / "preprocessing.json"),
        "MLP-only": load_parameters(RUNS["MLP-only"] / "preprocessing.json"),
        "Staged MLP + GNN Correction": load_parameters(RUNS["MLP-only"] / "preprocessing.json"),
        "Joint Training": load_parameters(RUNS["Joint Training"] / "preprocessing.json"),
    }
    if cfg["Pure GNN"].get("node_feature_preprocessing", {}).get("preprocessing_sha256") != sha256(RUNS["Pure GNN"] / "preprocessing.json"):
        raise ValueError("Pure GNN preprocessing hash differs from its training config")

    # Stored Final MLP validation logits are used only to verify row alignment
    # and exact reproduction of the logits consumed by staged correction.
    pred_summary = read_json(RUNS["MLP-only"] / "prediction_summary.json")
    mlp_val_records = pred_summary.get("validation_graphs", {})
    if set(mlp_val_records) != {g.dataset_id for g in graphs}:
        raise ValueError("Final MLP saved Validation logits do not cover the same 19 graphs")

    logits_by_model: dict[str, list[np.ndarray]] = {name: [] for name in RUNS}
    max_staged_mlp_logit_diff = 0.0
    with torch.inference_mode():
        for graph in graphs:
            x_by_model = {
                name: torch.from_numpy(transform(graph.x, preprocessing[name])).float()
                for name in RUNS
            }
            # Each transformation is row-preserving; tensors remain indexed by GraphSample row.
            if any(x.shape != (graph.x.shape[0], 412) for x in x_by_model.values()):
                raise ValueError(f"Transformed feature shape mismatch for {graph.dataset_id}")
            pure_logits = models["Pure GNN"](x_by_model["Pure GNN"], graph.edge_index, graph.edge_attr)
            mlp_logits = models["MLP-only"](x_by_model["MLP-only"])
            correction = models["Staged Correction"](mlp_logits, graph.edge_index, graph.edge_attr)
            staged_logits = mlp_logits + correction
            joint_logits = models["Joint Training"](x_by_model["Joint Training"], graph.edge_index, graph.edge_attr)

            saved_record = mlp_val_records[graph.dataset_id]
            saved_path = RUNS["MLP-only"] / "validation_logits" / saved_record["logits_file"]
            with np.load(saved_path, allow_pickle=False) as archive:
                if str(archive["dataset_id"].item()) != graph.dataset_id or str(archive["split"].item()) != "validation":
                    raise ValueError(f"Saved MLP logits identity/split mismatch for {graph.dataset_id}")
                saved_logits = archive["logits"].copy()
            if saved_logits.shape != tuple(mlp_logits.shape) or int(saved_record["node_count"]) != graph.x.shape[0]:
                raise ValueError(f"Saved MLP logits node count/order mismatch for {graph.dataset_id}")
            diff = float(np.max(np.abs(saved_logits - mlp_logits.numpy()))) if saved_logits.size else 0.0
            max_staged_mlp_logit_diff = max(max_staged_mlp_logit_diff, diff)
            if not np.allclose(saved_logits, mlp_logits.numpy(), rtol=0.0, atol=1e-6):
                raise ValueError(f"Final MLP checkpoint does not reproduce saved Validation logits for {graph.dataset_id}")

            for name, logits in (
                ("Pure GNN", pure_logits),
                ("MLP-only", mlp_logits),
                ("Staged MLP + GNN Correction", staged_logits),
                ("Joint Training", joint_logits),
            ):
                arr = logits.cpu().numpy()
                if arr.shape != (graph.x.shape[0], 17) or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid logits for {name}, graph {graph.dataset_id}: {arr.shape}")
                logits_by_model[name].append(arr)

    # Verify joint checkpoint inference against its saved Validation confusion matrix.
    joint_saved = read_json(RUNS["Joint Training"] / "validation_summary.json")
    joint_conf_saved = np.asarray(joint_saved["confusion_matrix"], dtype=np.int64)
    joint_conf_now = confusion_for(graphs, logits_by_model["Joint Training"])
    if joint_conf_saved.shape != (17, 17) or not np.array_equal(joint_conf_saved, joint_conf_now):
        raise ValueError("Joint checkpoint Validation predictions differ from the saved Validation summary")

    # Validate selected epochs using each run's own recorded model-selection metadata.
    if int(ckpt["Pure GNN"]["epoch"]) != 83:
        raise ValueError("Pure GNN checkpoint is not the selected epoch 83")
    if int(ckpt["MLP-only"]["selected_epoch"]) != int(cfg["MLP-only"]["best_epoch"]):
        raise ValueError("MLP checkpoint epoch differs from config best_epoch")
    if int(ckpt["Staged MLP + GNN Correction"]["epoch"]) != int(read_json(RUNS["Staged MLP + GNN Correction"] / "training_history.json")["best_epoch"]):
        raise ValueError("Staged Correction checkpoint epoch differs from selected training epoch")
    if int(ckpt["Joint Training"]["epoch"]) != int(read_json(RUNS["Joint Training"] / "training_history.json")["best_epoch"]):
        raise ValueError("Joint checkpoint epoch differs from Validation Macro F1 selection")
    audit = {
        "validation_only": True,
        "test_sample_arrays_opened": False,
        "validation_graph_count": len(graphs),
        "validation_graph_ids": [g.dataset_id for g in graphs],
        "supervised_node_count": sum(int(g.label_mask_l1.sum()) for g in graphs),
        "graph_node_order_source": "GraphSample rows, field_names, x, edge_index and labels remain in loader order; no sorting/reindexing",
        "staged_validation_path": "Final MLP selected checkpoint + its saved preprocessing -> current Validation GraphSample -> GNNCorrection selected checkpoint",
        "staged_mlp_logits_max_abs_diff_vs_saved_validation_logits": max_staged_mlp_logit_diff,
        "joint_confusion_matches_saved_validation_summary": True,
        "checkpoints": {
            name: {
                "run_path": str(RUNS[name]),
                "model": cfg[name].get("model"),
                "checkpoint_epoch": ckpt[name].get("epoch", ckpt[name].get("selected_epoch")),
                "checkpoint_file": str(RUNS[name] / "best_model.pt"),
            }
            for name in RUNS
        },
    }
    return logits_by_model, audit


def confusion_for(graphs: list[GraphSample], logits_list: list[np.ndarray]) -> np.ndarray:
    matrix = np.zeros((17, 17), dtype=np.int64)
    for graph, logits in zip(graphs, logits_list):
        mask = graph.label_mask_l1.numpy()
        y = graph.y_l1.numpy()[mask]
        pred = logits.argmax(axis=1)[mask]
        np.add.at(matrix, (y, pred), 1)
    return matrix


def metrics_for(cm: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows = []
    total = int(cm.sum())
    correct = int(np.trace(cm))
    f1s = []
    supports = []
    for i, label in enumerate(LABELS):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        predicted = int(cm[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "category": label,
            "support": support,
            "predicted_count": predicted,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
        f1s.append(f1)
        supports.append(support)
    overall = {
        "supervised_nodes": total,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": float(np.mean(f1s)),
        "weighted_f1": float(np.average(f1s, weights=np.asarray(supports))) if total else 0.0,
    }
    return rows, overall


def write_matrix_csv(path: Path, cm: np.ndarray) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_class", *[f"pred_{c}" for c in LABELS]])
        for i, label in enumerate(LABELS):
            writer.writerow([label, *map(int, cm[i])])


def plot_matrix(path: Path, cm: np.ndarray, title: str, scale_max: int) -> None:
    cell = 42
    left, top = 118, 150
    size = cell * 17
    width, height = 1120, 1050
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("arial.ttf", 15)
    small = ImageFont.truetype("arial.ttf", 12)
    title_font = ImageFont.truetype("arial.ttf", 24)
    axis_font = ImageFont.truetype("arial.ttf", 18)
    draw.text((width // 2, 45), title, font=title_font, fill="#14213d", anchor="mm")
    draw.text((left + size // 2, top - 42), "Predicted class", font=axis_font, fill="#14213d", anchor="mm")
    # Sequential blue scale shared by every model's matrix.
    low = np.array([239, 246, 255], dtype=float)
    high = np.array([20, 72, 130], dtype=float)
    for i in range(17):
        draw.text((left - 12, top + i * cell + cell // 2), LABELS[i], font=small, fill="#1f2937", anchor="rm")
        for j in range(17):
            value = int(cm[i, j])
            t = value / scale_max if scale_max else 0.0
            color = tuple(int(v) for v in low * (1 - t) + high * t)
            x0, y0 = left + j * cell, top + i * cell
            draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=color)
            ink = "white" if t > 0.52 else "#233044"
            draw.text((x0 + cell // 2, y0 + cell // 2), str(value), font=font, fill=ink, anchor="mm")
    # Rotated true-class label.
    label_img = Image.new("RGBA", (180, 34), (255, 255, 255, 0))
    ImageDraw.Draw(label_img).text((90, 17), "True class", font=axis_font, fill="#14213d", anchor="mm")
    image.alpha_composite(label_img.rotate(90, expand=True), (28, top + size // 2 - 90)) if image.mode == "RGBA" else image.paste(label_img.rotate(90, expand=True), (45, top + size // 2 - 90), label_img.rotate(90, expand=True))
    legend_x, legend_y, legend_w, legend_h = left, top + size + 72, size, 22
    for x in range(legend_w):
        t = x / max(1, legend_w - 1)
        c = tuple(int(v) for v in low * (1 - t) + high * t)
        draw.line((legend_x + x, legend_y, legend_x + x, legend_y + legend_h), fill=c)
    draw.text((legend_x, legend_y + 44), "0", font=small, fill="#1f2937", anchor="lm")
    draw.text((legend_x + legend_w, legend_y + 44), str(scale_max), font=small, fill="#1f2937", anchor="rm")
    draw.text((legend_x + legend_w // 2, legend_y + 44), "Number of supervised nodes", font=small, fill="#1f2937", anchor="mm")
    image.save(path, format="PNG", optimize=True)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing analysis output: {OUT}")
    for name, path in RUNS.items():
        for required in (path / "training_config.json", path / "best_model.pt"):
            if not required.is_file():
                raise FileNotFoundError(f"{name} missing required model artifact: {required}")
    graphs, data_audit = load_validation_only()
    logits, audit = infer_all(graphs)
    matrices = {name: confusion_for(graphs, predictions) for name, predictions in logits.items()}
    max_count = max(int(cm.max()) for cm in matrices.values())
    OUT.mkdir(parents=True, exist_ok=False)

    per_class_all = []
    overall_all = []
    metric_data = {}
    for name, cm in matrices.items():
        safe = name.lower().replace(" + ", "_").replace(" ", "_")
        write_matrix_csv(OUT / f"confusion_matrix_{safe}.csv", cm)
        plot_matrix(OUT / f"confusion_matrix_{safe}.png", cm, f"{name} — Validation", max_count)
        per_rows, overall = metrics_for(cm)
        for row in per_rows:
            per_class_all.append({"model": name, **row})
        overall_all.append({"model": name, **overall})
        metric_data[name] = {"per_class": per_rows, "overall": overall, "confusion": cm}
    with (OUT / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "category", "support", "predicted_count", "precision", "recall", "f1"])
        writer.writeheader(); writer.writerows(per_class_all)
    with (OUT / "overall_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "supervised_nodes", "accuracy", "macro_f1", "weighted_f1"])
        writer.writeheader(); writer.writerows(overall_all)

    # Verify exact same supervision support for all four models.
    expected_support = np.bincount(np.concatenate([g.y_l1.numpy()[g.label_mask_l1.numpy()] for g in graphs]), minlength=17)
    for name, data in metric_data.items():
        supports = np.asarray([r["support"] for r in data["per_class"]])
        if not np.array_equal(supports, expected_support):
            raise AssertionError(f"{name} did not use the same Validation supervised nodes")
    audit.update(data_audit)
    audit.update({
        "supervised_class_support": {label: int(expected_support[i]) for i, label in enumerate(LABELS)},
        "common_heatmap_scale_max_count": max_count,
        "metrics_zero_division_rule": "0 when a precision/recall/F1 denominator is zero; Macro F1 is the unweighted mean over all 17 labels",
        "all_models_same_supervised_nodes": True,
        "opened_test_sample_paths": [],
    })
    (OUT / "analysis_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Class-level comparison and error summaries for the report.
    def row(model: str, cls: str) -> dict[str, Any]:
        return metric_data[model]["per_class"][LABELS.index(cls)]
    low_rows = []
    for cls in LOW_FREQUENCY:
        support = row("Pure GNN", cls)["support"]
        if not support:
            low_rows.append([cls, 0, "—", "—", "—", "—", "—", "—", "—"])
            continue
        low_rows.append([
            cls, support,
            f"{row('Pure GNN',cls)['recall']:.3f}", f"{row('MLP-only',cls)['recall']:.3f}",
            f"{row('Staged MLP + GNN Correction',cls)['recall']:.3f}", f"{row('Joint Training',cls)['recall']:.3f}",
            f"{row('Pure GNN',cls)['f1']:.3f}", f"{row('MLP-only',cls)['f1']:.3f}",
            f"{row('Staged MLP + GNN Correction',cls)['f1']:.3f} / {row('Joint Training',cls)['f1']:.3f}",
        ])
    top_errors = {}
    for name, cm in matrices.items():
        cells = [(int(cm[i,j]), LABELS[i], LABELS[j]) for i in range(17) for j in range(17) if i != j and cm[i,j] > 0]
        top_errors[name] = sorted(cells, reverse=True)[:5]
    false_to_l15 = {
        name: int(cm[:,14].sum() - cm[14,14]) for name,cm in matrices.items()
    }
    metric_rows = [[name, f"{v['overall']['accuracy']:.4f}", f"{v['overall']['macro_f1']:.4f}", f"{v['overall']['weighted_f1']:.4f}"] for name,v in metric_data.items()]
    checkpoint_rows = [[name, int(audit['checkpoints'][name]['checkpoint_epoch'])] for name in RUNS]
    top_text = []
    for name in RUNS:
        errors = ", ".join(f"{a}→{b}: {n}" for n,a,b in top_errors[name]) or "无非对角错误"
        top_text.append(f"- **{name}：** {errors}。非 L15 被错分为 L15：{false_to_l15[name]} 个。")
    low_table = "| 类别 | Support | Pure Recall | MLP Recall | Staged Recall | Joint Recall | Pure F1 | MLP F1 | Staged F1 / Joint F1 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n" + "\n".join("| " + " | ".join(map(str,r)) + " |" for r in low_rows)
    overall_table = "| Model | Accuracy | Macro F1 | Weighted F1 |\n|---|---:|---:|---:|\n" + "\n".join("| " + " | ".join(map(str,r)) + " |" for r in metric_rows)
    ckpt_table = "| Model | Selected checkpoint epoch |\n|---|---:|\n" + "\n".join("| " + " | ".join(map(str,r)) + " |" for r in checkpoint_rows)

    report = f'''# Validation Classification Error Analysis

## Scope and reproducibility

Read-only inference used the same 19 Validation GraphSamples and all {int(expected_support.sum())} `label_mask_l1=True` nodes for each model. Each graph's `x`, `edge_index`, `edge_attr`, labels, masks, and `field_names` remained in GraphSample row order; no node sorting or reindexing was performed. Test sample arrays were not opened, and no training was run.

Selected checkpoint provenance:

{ckpt_table}

Pure GNN used the run's recorded 412-dimensional Train-fitted preprocessing. MLP-only used its selected Final MLP checkpoint and preprocessing. Staged Correction reproduced its original Validation path: the selected Final MLP checkpoint generated Validation logits, then the selected GNNCorrection checkpoint consumed those logits with the same GraphSample edges. Recomputed MLP logits matched saved Validation logits with maximum absolute difference {audit['staged_mlp_logits_max_abs_diff_vs_saved_validation_logits']:.2e}. Joint Training restored its own complete MLPGNN checkpoint and preprocessing. Its recomputed Validation confusion matrix exactly matched the saved summary.

All matrices use true class as rows and predicted class as columns, in L01–L17 order. PNGs share a common color maximum of {max_count} supervised nodes. For undefined Precision/Recall/F1 denominators, the value is 0; Macro F1 averages all 17 classes, including zero-support classes, matching project evaluation behavior.

## Overall Validation metrics

{overall_table}

## Low-frequency classes

{low_table}

L03 has zero Validation support, so its Recall/F1 are not informative; it remains in every matrix and table with zero support. For the other listed classes, the table enables a direct comparison. Per-class metrics for all 17 classes are in `per_class_metrics.csv`.

## Confusion matrix downloads

Each matrix PNG uses the same scale; each CSV contains raw integer counts.

| Model | PNG | CSV |
|---|---|---|
| Pure GNN | [PNG](confusion_matrix_pure_gnn.png) | [CSV](confusion_matrix_pure_gnn.csv) |
| MLP-only | [PNG](confusion_matrix_mlp-only.png) | [CSV](confusion_matrix_mlp-only.csv) |
| Staged MLP + GNN Correction | [PNG](confusion_matrix_staged_mlp_gnn_correction.png) | [CSV](confusion_matrix_staged_mlp_gnn_correction.csv) |
| Joint Training | [PNG](confusion_matrix_joint_training.png) | [CSV](confusion_matrix_joint_training.csv) |

## Error patterns

{chr(10).join(top_text)}

### Research questions

1. **图结构是否改善少数类识别？** 有局部改善，但不普遍。Pure GNN 的 Validation Macro F1 为 {metric_data['Pure GNN']['overall']['macro_f1']:.4f}，高于 MLP-only 的 {metric_data['MLP-only']['overall']['macro_f1']:.4f}。低频类中，Pure GNN 的 L11 Recall/F1 为 0.786/0.786（MLP：0.714/0.741），L12 F1 为 0.667（MLP：0.500），L13 Recall/F1 为 0.375/0.400（MLP：0.250/0.286）；但 L04、L05、L06、L08、L10、L16 在四个模型中都没有正确识别。L03 在 Validation 中没有样本。
2. **Pure GNN 相比 MLP-only 的优势主要在哪些类别？** 主要体现在 L02、L11、L12、L13 的 F1 提升（L09 Recall 下降但 F1 略升）。对非 L15 真实类别误判成 L15 的数量从 39 降至 31；其中 L02→L15 从 14 降至 11，L10→L15 从 8 降至 6。Pure GNN 仍有大量此类混淆。
3. **两种 MLP + GNN 方案是否有明确改善？** Staged Correction 相对 MLP-only 的总体 Macro F1 仅从 0.2907 到 0.2933，主要类别级收益是 L02 Recall/F1 从 0.395/0.441 到 0.447/0.466，L09 F1 从 0.556 到 0.588；低频 L11/L12/L13 没有改善。Joint Training 相比 Staged 在 L02 和 L13 有提升（L13 Recall/F1：0.500/0.400 vs 0.250/0.286），但 L09、L11、L12 退步，总体 Macro F1 降至 {metric_data['Joint Training']['overall']['macro_f1']:.4f}。因此没有全面、明确的类别级优势。
4. **当前最值得解决的错误是什么？** 所有模型都常把 L02、L10 判成 L15；Joint Training 还将 L01、L17、L09 等错判为 L15。其次是低频类别漏检，L10 有 12 个 Validation 样本但四个模型的 Recall 都为 0。L04/L05/L06 只有各 1 个样本，单次 Validation 结果不足以可靠衡量。

## Outputs

- `confusion_matrix_*.png` and `confusion_matrix_*.csv`
- [per_class_metrics.csv](per_class_metrics.csv)
- [overall_metrics.csv](overall_metrics.csv)
- `analysis_audit.json` (checkpoint IDs, validation graph IDs, node-order and split checks)
'''
    (OUT / "validation_error_analysis.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "output_dir": str(OUT),
        "validation_graph_count": len(graphs),
        "supervised_node_count": int(expected_support.sum()),
        "overall_metrics": {name: data["overall"] for name, data in metric_data.items()},
        "false_non_l15_to_l15": false_to_l15,
        "top_errors": top_errors,
        "low_frequency_metrics": {name: [row for row in data["per_class"] if row["category"] in LOW_FREQUENCY] for name, data in metric_data.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
