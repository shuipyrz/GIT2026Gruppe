"""Train Model A with the official graph splits and node-level supervision."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from machine_learning.models import PureGNN
from machine_learning.models.mlp_preprocessing import load_parameters, transform
from machine_learning.training_data import GraphSample, load_graph_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "training_runs"
MLP_PREPROCESSING_RUN_ID = "run_20261215T222744_636187Z"
MLP_PREPROCESSING_RUN_DIR = (
    Path(__file__).resolve().parent / "mlp_final_runs" / MLP_PREPROCESSING_RUN_ID
)
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_SEED = 20261215
SMOKE_EPOCHS = 2
SMOKE_GRAPH_COUNTS = {"train": 8, "validation": 3, "test": 3}
MODEL_CONFIG = {
    "input_dim": 412,
    "edge_dim": 6,
    "hidden_dim": 64,
    "num_layers": 2,
    "num_classes": 17,
}
HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "train_supervised_nodes",
    "train_graphs_used",
    "train_graphs_skipped",
    "validation_loss",
    "validation_accuracy",
    "validation_supervised_nodes",
    "validation_graphs_used",
    "best_validation_epoch",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _supervised_node_count(graphs: list[GraphSample]) -> int:
    return sum(int(graph.label_mask_l1.sum().item()) for graph in graphs)


def _preprocess_official_splits(
    split_graphs: dict[str, list[GraphSample]],
    manifest_path: Path,
    metadata_path: Path,
) -> tuple[dict[str, list[GraphSample]], dict[str, Any], dict[str, Any]]:
    """Load MLP-400's train-fitted parameters and transform x only."""
    source_config_path = MLP_PREPROCESSING_RUN_DIR / "training_config.json"
    source_parameters_path = MLP_PREPROCESSING_RUN_DIR / "preprocessing.json"
    if not source_config_path.is_file() or not source_parameters_path.is_file():
        raise FileNotFoundError(
            f"Required MLP preprocessing source is incomplete: {MLP_PREPROCESSING_RUN_DIR}"
        )
    source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
    if source_config.get("model") != "NodeMLP" or source_config.get("max_epochs") != 400:
        raise ValueError("Preprocessing source run is not the expected MLP 400 Epoch run")
    if source_config.get("best_epoch") != 247:
        raise ValueError("Preprocessing source run does not record best epoch 247")

    manifest_sha256 = _sha256(manifest_path)
    metadata_sha256 = _sha256(metadata_path)
    if source_config.get("official_manifest_sha256") != manifest_sha256:
        raise ValueError("MLP preprocessing source uses a different official split manifest")
    if source_config.get("graph_metadata_sha256") != metadata_sha256:
        raise ValueError("MLP preprocessing source uses different graph metadata")

    train_graphs = split_graphs["train"]
    actual_train_ids = {graph.dataset_id for graph in train_graphs}
    source_train_ids = set(source_config.get("train_graph_ids", []))
    if len(actual_train_ids) != len(train_graphs) or actual_train_ids != source_train_ids:
        raise ValueError("Current official Train Graph IDs differ from MLP preprocessing fit Graph IDs")
    fit_node_count = sum(int(graph.x.shape[0]) for graph in train_graphs)
    if source_config.get("train_preprocessing_fit_graph_count") != len(train_graphs):
        raise ValueError("MLP preprocessing source fit Graph count is not the official Train count")
    if source_config.get("train_preprocessing_fit_node_count") != fit_node_count:
        raise ValueError("MLP preprocessing source fit node count differs from the official Train data")

    parameters = load_parameters(source_parameters_path)
    if parameters.get("feature_dimension") != 412:
        raise ValueError("Loaded MLP preprocessing parameters are not 412-dimensional")
    if parameters.get("fit_row_count") != fit_node_count:
        raise ValueError("Preprocessing parameter fit_row_count differs from the 88 Train Graph nodes")

    source_preprocessing_sha256 = _sha256(source_parameters_path)
    params_before = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
    processed: dict[str, list[GraphSample]] = {}
    split_audit: dict[str, Any] = {}
    for split, graphs in split_graphs.items():
        processed_graphs: list[GraphSample] = []
        node_total = 0
        for graph in graphs:
            transformed_x = torch.from_numpy(transform(graph.x, parameters))
            expected_shape = (int(graph.x.shape[0]), 412)
            if tuple(transformed_x.shape) != expected_shape:
                raise AssertionError(f"{graph.dataset_id}: transformed x shape is {tuple(transformed_x.shape)}")
            if transformed_x.dtype != torch.float32 or not torch.isfinite(transformed_x).all():
                raise AssertionError(f"{graph.dataset_id}: transformed x is not finite float32")
            if transformed_x.shape[0] != graph.x.shape[0] or len(graph.field_names) != graph.x.shape[0]:
                raise AssertionError(f"{graph.dataset_id}: node count/order metadata changed")

            transformed_graph = replace(graph, x=transformed_x)
            for name in ("edge_index", "edge_attr", "y_l1", "label_mask_l1"):
                original_value = getattr(graph, name)
                transformed_value = getattr(transformed_graph, name)
                if transformed_value is not original_value or not torch.equal(transformed_value, original_value):
                    raise AssertionError(f"{graph.dataset_id}: {name} changed during feature transform")
            for name in ("dataset_id", "dataset_name", "split", "field_names", "review_status"):
                if getattr(transformed_graph, name) != getattr(graph, name):
                    raise AssertionError(f"{graph.dataset_id}: GraphSample metadata {name} changed")
            processed_graphs.append(transformed_graph)
            node_total += int(transformed_x.shape[0])
        processed[split] = processed_graphs
        split_audit[split] = {
            "graph_count": len(graphs),
            "node_count": node_total,
            "dataset_ids": sorted(graph.dataset_id for graph in graphs),
            "operation": "transform only",
            "same_parameters_sha256": source_preprocessing_sha256,
        }
    params_after = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
    if params_after != params_before:
        raise AssertionError("transform mutated the loaded preprocessing parameters")

    audit = {
        "source_run_id": MLP_PREPROCESSING_RUN_ID,
        "source_run_path": str(MLP_PREPROCESSING_RUN_DIR),
        "source_training_config_sha256": _sha256(source_config_path),
        "source_preprocessing_path": str(source_parameters_path),
        "source_preprocessing_sha256": source_preprocessing_sha256,
        "feature_dimension": parameters["feature_dimension"],
        "feature_names_sha256": parameters["feature_names_sha256"],
        "fit_split": "train",
        "fit_graph_count": len(train_graphs),
        "fit_node_count": fit_node_count,
        "fit_dataset_ids": sorted(actual_train_ids),
        "validation_used_for_fit": False,
        "test_used_for_fit": False,
        "split_transform_audit": split_audit,
        "manifest_sha256": manifest_sha256,
        "graph_metadata_sha256": metadata_sha256,
    }
    return processed, parameters, audit


def evaluate_split(
    model: PureGNN,
    graphs: list[GraphSample],
    device: torch.device,
) -> dict[str, Any]:
    """Compute node-weighted loss and accuracy without gradients."""
    model.eval()
    loss_sum = 0.0
    correct = 0
    supervised_nodes = 0
    graphs_used = 0
    with torch.no_grad():
        for graph in graphs:
            mask = graph.label_mask_l1
            node_count = int(mask.sum().item())
            if node_count == 0:
                continue
            logits = model(
                graph.x.to(device),
                graph.edge_index.to(device),
                graph.edge_attr.to(device),
            )
            labels = graph.y_l1.to(device)
            selected_logits = logits[mask.to(device)]
            selected_labels = labels[mask.to(device)]
            loss_sum += float(F.cross_entropy(selected_logits, selected_labels, reduction="sum"))
            correct += int((selected_logits.argmax(dim=1) == selected_labels).sum().item())
            supervised_nodes += node_count
            graphs_used += 1
    if supervised_nodes == 0:
        raise ValueError("Split contains no supervised L1 nodes")
    return {
        "loss": loss_sum / supervised_nodes,
        "accuracy": correct / supervised_nodes,
        "supervised_node_count": supervised_nodes,
        "evaluated_graph_count": graphs_used,
        "split_graph_count": len(graphs),
    }


def train_epoch(
    model: PureGNN,
    optimizer: torch.optim.Optimizer,
    graphs: list[GraphSample],
    device: torch.device,
    generator: torch.Generator,
) -> dict[str, Any]:
    """Accumulate node-weighted gradients across separate graphs for one update."""
    total_supervised = _supervised_node_count(graphs)
    if total_supervised == 0:
        raise ValueError("Train split contains no supervised L1 nodes")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    order = torch.randperm(len(graphs), generator=generator).tolist()
    loss_sum = 0.0
    correct = 0
    graphs_used = 0
    graphs_skipped = 0

    for graph_index in order:
        graph = graphs[graph_index]
        mask = graph.label_mask_l1
        node_count = int(mask.sum().item())
        if node_count == 0:
            graphs_skipped += 1
            continue

        logits = model(
            graph.x.to(device),
            graph.edge_index.to(device),
            graph.edge_attr.to(device),
        )
        labels = graph.y_l1.to(device)
        selected_logits = logits[mask.to(device)]
        selected_labels = labels[mask.to(device)]
        graph_loss_sum = F.cross_entropy(selected_logits, selected_labels, reduction="sum")
        (graph_loss_sum / total_supervised).backward()
        loss_sum += float(graph_loss_sum.detach())
        correct += int((selected_logits.detach().argmax(dim=1) == selected_labels).sum().item())
        graphs_used += 1

    optimizer.step()
    return {
        "loss": loss_sum / total_supervised,
        "accuracy": correct / total_supervised,
        "supervised_node_count": total_supervised,
        "graphs_used": graphs_used,
        "graphs_skipped": graphs_skipped,
    }


def _create_run_dir(output_dir: Path | None, smoke_test: bool) -> Path:
    if output_dir is None:
        prefix = "smoke" if smoke_test else "run"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output_dir = DEFAULT_RUNS_DIR / f"{prefix}_{stamp}"
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    return output_dir


def _write_history(path: Path, row: dict[str, Any], first: bool) -> None:
    with path.open("w" if first else "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        if first:
            writer.writeheader()
        writer.writerow(row)


def _evaluate_saved_checkpoint(
    model: PureGNN,
    checkpoint_path: Path,
    validation_graphs: list[GraphSample],
    test_graphs: list[GraphSample],
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_result = evaluate_split(model, validation_graphs, device)
    test_result = evaluate_split(model, test_graphs, device)
    return {
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_loss": float(checkpoint["validation_loss"]),
        "final_validation": validation_result,
        "test": test_result,
    }


def run_training(
    *,
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
    output_dir: Path | None = None,
    smoke_test: bool = False,
    device_name: str = "cpu",
    model_cls: type[PureGNN] = PureGNN,
) -> dict[str, Any]:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if smoke_test:
        epochs = SMOKE_EPOCHS

    set_seed(seed)
    device = torch.device(device_name)
    dataset = load_graph_dataset(strict=True)
    split_graphs = {
        split: dataset.get_split(split)
        for split in ("train", "validation", "test")
    }
    full_split_sizes = {split: len(graphs) for split, graphs in split_graphs.items()}
    manifest_path = PROJECT_ROOT / "machine_learning/graph_split_analysis/graph_split_manifest.csv"
    statistics_path = PROJECT_ROOT / "machine_learning/graph_split_analysis/split_statistics.csv"
    metadata_path = PROJECT_ROOT / "machine_learning/graph_assembly/output_v2/graph_metadata.json"
    split_graphs, preprocessing, preprocessing_audit = _preprocess_official_splits(
        split_graphs, manifest_path, metadata_path
    )
    if smoke_test:
        split_graphs = {
            split: graphs[:SMOKE_GRAPH_COUNTS[split]]
            for split, graphs in split_graphs.items()
        }
    if any(not graphs for graphs in split_graphs.values()):
        raise ValueError("Train, validation, and test splits must all contain graphs")

    run_dir = _create_run_dir(output_dir, smoke_test)
    model = model_cls(**MODEL_CONFIG).to(device)
    initial_parameters = (
        [parameter.detach().clone() for parameter in model.parameters()]
        if smoke_test
        else None
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    order_generator = torch.Generator(device="cpu").manual_seed(seed)
    copied_preprocessing_path = run_dir / "preprocessing.json"
    shutil.copy2(MLP_PREPROCESSING_RUN_DIR / "preprocessing.json", copied_preprocessing_path)
    preprocessing_sha256 = _sha256(copied_preprocessing_path)
    if preprocessing_sha256 != preprocessing_audit["source_preprocessing_sha256"]:
        raise AssertionError("Copied preprocessing file differs from its verified source")
    (run_dir / "preprocessing_audit.json").write_text(
        json.dumps(preprocessing_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    config = {
        "model": model_cls.__name__,
        "model_config": MODEL_CONFIG,
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "epochs": epochs,
        "random_seed": seed,
        "device": str(device),
        "loss": "CrossEntropyLoss (node-weighted across each split)",
        "gradient_update": "one optimizer step per epoch after accumulating normalized per-node gradients across separate graphs",
        "input_features": {"node_dim": 412, "edge_dim": 6},
        "labels": {"taxonomy": "L01-L17", "num_classes": MODEL_CONFIG["num_classes"], "target": "y_l1", "mask": "label_mask_l1"},
        "official_split_counts": full_split_sizes,
        "graphs_used_this_run": {split: len(graphs) for split, graphs in split_graphs.items()},
        "smoke_test": smoke_test,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "split_statistics_path": str(statistics_path),
        "split_statistics_sha256": _sha256(statistics_path),
        "graph_metadata_path": str(metadata_path),
        "graph_metadata_sha256": _sha256(metadata_path),
        "l1_code_to_index": dataset.l1_code_to_index,
        "node_feature_preprocessing": {
            "enabled": True,
            "implementation": "machine_learning.models.mlp_preprocessing",
            "source_run_id": MLP_PREPROCESSING_RUN_ID,
            "source_preprocessing_path": str(MLP_PREPROCESSING_RUN_DIR / "preprocessing.json"),
            "run_copy_path": str(copied_preprocessing_path),
            "preprocessing_sha256": preprocessing_sha256,
            "feature_dimension": preprocessing["feature_dimension"],
            "feature_names_sha256": preprocessing["feature_names_sha256"],
            "fit_split": "train",
            "fit_graph_count": preprocessing_audit["fit_graph_count"],
            "fit_node_count": preprocessing_audit["fit_node_count"],
            "fit_dataset_ids": preprocessing_audit["fit_dataset_ids"],
            "validation_used_for_fit": False,
            "test_used_for_fit": False,
            "split_operations": {split: "transform only" for split in ("train", "validation", "test")},
        },
    }
    (run_dir / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    history_path = run_dir / "epoch_history.csv"
    checkpoint_path = run_dir / "best_model.pt"
    best_validation_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        train_result = train_epoch(
            model,
            optimizer,
            split_graphs["train"],
            device,
            order_generator,
        )
        validation_result = evaluate_split(model, split_graphs["validation"], device)
        is_best = validation_result["loss"] < best_validation_loss
        if is_best:
            best_validation_loss = validation_result["loss"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": best_validation_loss,
                    "preprocessing_sha256": preprocessing_sha256,
                    "preprocessing_source_run_id": MLP_PREPROCESSING_RUN_ID,
                },
                checkpoint_path,
            )
        _write_history(
            history_path,
            {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "train_accuracy": train_result["accuracy"],
                "train_supervised_nodes": train_result["supervised_node_count"],
                "train_graphs_used": train_result["graphs_used"],
                "train_graphs_skipped": train_result["graphs_skipped"],
                "validation_loss": validation_result["loss"],
                "validation_accuracy": validation_result["accuracy"],
                "validation_supervised_nodes": validation_result["supervised_node_count"],
                "validation_graphs_used": validation_result["evaluated_graph_count"],
                "best_validation_epoch": best_epoch,
            },
            first=epoch == 1,
        )
        print(
            f"Epoch {epoch:03d}/{epochs}: train_loss={train_result['loss']:.6f} "
            f"validation_loss={validation_result['loss']:.6f} "
            f"validation_accuracy={validation_result['accuracy']:.4f}"
            f"{' [best]' if is_best else ''}"
        )

    if best_epoch == 0 or not checkpoint_path.is_file():
        raise RuntimeError("No best-model checkpoint was produced")
    parameters_updated = (
        any(
            not torch.equal(before, after.detach())
            for before, after in zip(initial_parameters, model.parameters())
        )
        if initial_parameters is not None
        else None
    )
    if smoke_test and not parameters_updated:
        raise RuntimeError("Smoke test did not update any model parameters")
    evaluation = _evaluate_saved_checkpoint(
        model,
        checkpoint_path,
        split_graphs["validation"],
        split_graphs["test"],
        device,
    )
    evaluation["test"]["participating_graph_count"] = evaluation["test"]["evaluated_graph_count"]
    evaluation["test"]["total_graph_count_in_split"] = evaluation["test"]["split_graph_count"]
    evaluation["test"]["participating_supervised_node_count"] = evaluation["test"]["supervised_node_count"]
    evaluation["note"] = (
        "Smoke-test metrics are only a pipeline check and are not formal experimental results."
        if smoke_test
        else "Test metrics were computed once using the validation-selected best checkpoint."
    )
    evaluation["smoke_test_parameters_updated"] = parameters_updated
    evaluation["preprocessing"] = {
        "source_run_id": MLP_PREPROCESSING_RUN_ID,
        "preprocessing_sha256": preprocessing_sha256,
        "feature_dimension": preprocessing["feature_dimension"],
        "fit_graph_count": preprocessing_audit["fit_graph_count"],
        "fit_node_count": preprocessing_audit["fit_node_count"],
        "validation_test_used_for_fit": False,
    }
    (run_dir / "final_evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    result = {
        "run_dir": str(run_dir),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "final_validation": evaluation["final_validation"],
        "test": evaluation["test"],
        "trainable_parameter_count": parameter_count,
        "smoke_test": smoke_test,
        "preprocessing_audit": preprocessing_audit,
    }
    print(
        f"Best epoch: {best_epoch}; final test loss={evaluation['test']['loss']:.6f}; "
        f"accuracy={evaluation['test']['accuracy']:.4f}; "
        f"graphs={evaluation['test']['participating_graph_count']}; "
        f"supervised_nodes={evaluation['test']['participating_supervised_node_count']}"
    )
    print(f"Run output: {run_dir}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    run_training(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        output_dir=args.output_dir,
        smoke_test=args.smoke_test,
        device_name=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
