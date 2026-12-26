from pathlib import Path
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split


def main():
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from train.train_classifier import load_dataset, config
    from pipeline.classifier import DocumentClassifier

    try:
        import seaborn as sns

        has_sns = True
        sns.set_theme(style="whitegrid", context="notebook")
    except Exception:
        has_sns = False

    default_samples = config["dataset"].get("samples_per_category", 75)
    samples_per_category = int(os.environ.get("DOCUMIND_SAMPLES_PER_CATEGORY", default_samples))
    val_fraction = 0.2
    random_state = 42

    dataset_path = root / config["dataset"].get("path", "DATASETS")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    texts, labels, label_map = load_dataset(str(dataset_path), samples_per_category)
    id_to_label = {v: k for k, v in label_map.items()}
    class_names = [id_to_label[i] for i in range(len(label_map))]

    _, val_texts, _, val_y = train_test_split(
        texts,
        labels,
        test_size=val_fraction,
        random_state=random_state,
        stratify=labels,
    )

    y_true = [id_to_label[i] for i in val_y]

    clf = DocumentClassifier()
    if not clf.is_loaded:
        raise RuntimeError("Classifier not loaded. Train first: python train/train_classifier.py")

    y_pred = []
    for text in val_texts:
        pred, _ = clf.predict(text)
        y_pred.append(pred)

    accuracy = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_names, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_names, average="weighted", zero_division=0
    )
    p_pc, r_pc, f1_pc, support_pc = precision_recall_fscore_support(
        y_true, y_pred, labels=class_names, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    out_dir = root / "notebooks" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Accuracy image
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(["Accuracy"], [accuracy], color="#2563eb")
    ax.set_ylim(0, 1.0)
    ax.set_title("Overall Accuracy")
    ax.set_ylabel("Score")
    ax.text(0, accuracy + 0.02, f"{accuracy:.4f}", ha="center")
    plt.tight_layout()
    fig.savefig(out_dir / "accuracy.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2) Precision / Recall / F1 macro+weighted image
    fig, ax = plt.subplots(figsize=(8, 4))
    labels_prf = [
        "Precision (Macro)",
        "Recall (Macro)",
        "F1 (Macro)",
        "Precision (Weighted)",
        "Recall (Weighted)",
        "F1 (Weighted)",
    ]
    values_prf = [p_macro, r_macro, f1_macro, p_weighted, r_weighted, f1_weighted]
    ax.bar(labels_prf, values_prf, color=["#0ea5e9"] * 3 + ["#16a34a"] * 3)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 (Macro + Weighted)")
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(values_prf):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / "macro_weighted_prf1.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3) Confusion matrix (counts)
    fig, ax = plt.subplots(figsize=(10, 8))
    if has_sns:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
    else:
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
    ax.set_title("Confusion Matrix (Counts)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_counts.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4) Confusion matrix (normalized)
    fig, ax = plt.subplots(figsize=(10, 8))
    if has_sns:
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
    else:
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
    ax.set_title("Confusion Matrix (Row-Normalized)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_normalized.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5) Per-class precision/recall/F1 grouped bar chart
    x = np.arange(len(class_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 0.75), 5))
    ax.bar(x - width, p_pc, width, label="Precision")
    ax.bar(x, r_pc, width, label="Recall")
    ax.bar(x + width, f1_pc, width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision / Recall / F1")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_dir / "per_class_prf1_grouped.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 6) Export metrics CSV
    rows = []
    for i, name in enumerate(class_names):
        rows.append(
            {
                "category": name,
                "precision": float(p_pc[i]),
                "recall": float(r_pc[i]),
                "f1": float(f1_pc[i]),
                "support": int(support_pc[i]),
            }
        )
    rows.extend(
        [
            {
                "category": "macro_avg",
                "precision": float(p_macro),
                "recall": float(r_macro),
                "f1": float(f1_macro),
                "support": int(sum(support_pc)),
            },
            {
                "category": "weighted_avg",
                "precision": float(p_weighted),
                "recall": float(r_weighted),
                "f1": float(f1_weighted),
                "support": int(sum(support_pc)),
            },
        ]
    )
    pd.DataFrame(rows).to_csv(out_dir / "classification_metrics.csv", index=False)

    # 7) Export text report
    report_text = classification_report(y_true, y_pred, labels=class_names, zero_division=0)
    summary_lines = [
        f"accuracy={accuracy:.6f}",
        f"precision_macro={p_macro:.6f}",
        f"recall_macro={r_macro:.6f}",
        f"f1_macro={f1_macro:.6f}",
        f"precision_weighted={p_weighted:.6f}",
        f"recall_weighted={r_weighted:.6f}",
        f"f1_weighted={f1_weighted:.6f}",
        "",
        "classification_report:",
        report_text,
    ]
    (out_dir / "metrics_report.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("Generated artifacts in:", out_dir)
    for p in sorted(out_dir.glob("*")):
        print("-", p.name)


if __name__ == "__main__":
    main()

