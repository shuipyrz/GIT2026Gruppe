"""Load every official graph, validate it, and write JSON/Markdown reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .loader import DEFAULT_GRAPH_DIR, DEFAULT_MANIFEST, DEFAULT_METADATA, EXPECTED_L1_CODES, load_graph_dataset


def _markdown(report: dict) -> str:
    lines = [
        "# 训练数据加载与校验报告",
        "",
        f"整体校验：**{'通过' if report['overall_pass'] else '未通过'}**",
        "",
        "## 汇总",
        "",
        "| 项目 | 结果 |",
        "|---|---:|",
        f"| 成功加载 Graph | {report['loaded_graph_count']} / {report['expected_graph_count']} |",
        f"| 总节点 | {report['total_node_count']} |",
        f"| 总边 | {report['total_edge_count']} |",
        f"| 监督节点 | {report['supervised_node_count']} |",
        f"| SUGGESTED | {report['status_counts'].get('SUGGESTED', 0)} |",
        f"| REVIEW | {report['status_counts'].get('REVIEW', 0)} |",
        f"| 校验失败 Graph | {report['failed_graph_count']} |",
        f"| 错误项 | {report['error_count']} |",
        "",
        "## 划分与类别分布",
        "",
        "类别单元格为监督节点数 / 涉及 Graph 数。",
        "",
        "| L1 | Train | Validation | Test |",
        "|---|---:|---:|---:|",
    ]
    summaries = report["split_summary"]
    for code in EXPECTED_L1_CODES:
        cells = []
        for split in ("train", "validation", "test"):
            summary = summaries[split]
            cells.append(f"{summary['l1_node_counts'][code]} / {summary['l1_graph_counts'][code]}")
        lines.append(f"| {code} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines += [
        "",
        "| Split | Graph | 预期 | 节点 | 边 | 监督节点 | SUGGESTED | REVIEW |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        s = summaries[split]
        lines.append(
            f"| {split} | {s['graph_count']} | {s['expected_graph_count']} | {s['node_count']} | "
            f"{s['edge_count']} | {s['supervised_node_count']} | {s['suggested_count']} | {s['review_count']} |"
        )
    lines += [
        "",
        "## Schema 检查",
        "",
        f"- 节点特征：412 维；元数据名称及顺序与项目 A `FEATURE_NAMES` 匹配：{'是' if report['feature_names_match'] else '否'}。",
        f"- 边特征：6 维；定义顺序：`{', '.join(report['edge_feature_names'])}`。",
        "- NPZ/图元数据未嵌入边特征名称，因此加载器使用项目 A `EDGE_FEATURE_NAMES` 作为已定义顺序；数组列语义无法仅从 NPZ 独立反推。",
        "- 节点与边张量有限值、形状、dtype、节点索引范围、标签范围/mask 和 field_names 对齐均逐图检查。",
        "- L1 类别代码与整数映射来自原有项目 A 元数据；没有重编号。",
        "",
        "## 错误",
        "",
    ]
    if report["errors"]:
        lines += [f"- `{error['dataset_id']}`：{error['reason']}" for error in report["errors"]]
    else:
        lines.append("无。")
    lines += [
        "",
        "## 数据接口",
        "",
        "`GraphSample` 保留每个独立 Graph，包含 PyTorch 张量 `x`、`edge_index`、`edge_attr`、`y_l1`、`label_mask_l1`，以及 dataset_id、名称、split、field_names 和 review_status。可用 `LoadedGraphDataset.get_split('train'|'validation'|'test')` 分别访问。PyG 未安装时仍可直接使用 PyTorch 张量；`to_pyg_data()` 仅在安装 PyG 后可用。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", type=Path, default=DEFAULT_GRAPH_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    args = parser.parse_args(argv)
    dataset = load_graph_dataset(args.graph_dir, args.manifest, args.metadata, strict=False)
    report = dataset.validation_report
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.report_dir / "validation_report.md").write_text(_markdown(report), encoding="utf-8")
    print(
        f"Overall: {'PASS' if report['overall_pass'] else 'FAIL'}; "
        f"loaded {report['loaded_graph_count']}/126; "
        f"splits={report['split_counts']}; errors={report['error_count']}"
    )
    if report["errors"]:
        for error in report["errors"]:
            print(f"ERROR {error['dataset_id']}: {error['reason']}")
    print(f"Reports: {args.report_dir.resolve()}")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
