"""Train, compare and register the first model version.

Steps
1. Generate 14 days of historical sensor data (fixed seed -> reproducible).
2. Split by time: days 1-10 train, days 11-12 validation, days 13-14 test.
   Labels are never used for fitting; validation labels stand for the quality
   inspection records of the shop floor and are used to pick model and threshold.
3. Fit three simple detectors, pick the one with the best validation average
   precision (selection rule fixed before looking at test data).
4. Pick the threshold on validation: highest F1 with at most 10 false alarms
   per 1,000 normal items.
5. Report basic statistics on the untouched test period and register v1.

Usage: python -m iot_anomaly.model.train [--out reports] [--registry models]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from ..generator import ANOMALY_TYPES, SensorGenerator
from ..schema import FEATURES
from . import registry
from .build import build_model
from .detectors import DETECTORS

MAX_FALSE_ALARMS_PER_1000 = 10.0


def split_by_time(df: pd.DataFrame):
    day = (df["timestamp"] - df["timestamp"].min()).dt.days
    return df[day < 10], df[(day >= 10) & (day < 12)], df[day >= 12]


def X_of(df: pd.DataFrame) -> np.ndarray:
    return df[list(FEATURES)].to_numpy(dtype=float)


def choose_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Highest-F1 threshold whose false-alarm rate stays within the budget."""
    prec, rec, thr = precision_recall_curve(y, s)
    n_normal = int((y == 0).sum())
    best, best_f1 = float(thr[-1]), -1.0
    for p, r, t in zip(prec[:-1], rec[:-1], thr):
        fa = int(((s >= t) & (y == 0)).sum()) / n_normal * 1000
        if fa > MAX_FALSE_ALARMS_PER_1000:
            continue
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    return best


def evaluate(y: np.ndarray, s: np.ndarray, thr: float, labels: pd.Series | None = None) -> dict:
    pred = s >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    res = {
        "n": int(len(y)), "n_anomalies": int(y.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
        "false_alarms_per_1000": round(fp / (fp + tn) * 1000, 2),
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
        "average_precision": round(float(average_precision_score(y, s)), 4),
    }
    if labels is not None:
        res["recall_by_type"] = {
            t: round(float(pred[(labels == t).to_numpy()].mean()), 3) for t in ANOMALY_TYPES
        }
    return res


def describe(df: pd.DataFrame) -> dict:
    d = df[list(FEATURES)].describe().T[["mean", "std", "min", "max"]].round(2)
    return {
        "rows": int(len(df)),
        "anomaly_share": round(float(df["is_anomaly"].mean()), 4),
        "per_feature": d.to_dict(orient="index"),
        "per_type": df["label"].value_counts().to_dict(),
    }


def make_plots(df_test: pd.DataFrame, scores: np.ndarray, thr: float, comparison: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"normal": "#9aa5b1", "overheating": "#d64545", "bearing_noise": "#e8833a",
              "humidity_ingress": "#3b82c4", "decoupled": "#8e44ad"}

    # 1) feature space: temperature vs sound, coloured by label
    fig, ax = plt.subplots(figsize=(7, 5))
    sample = pd.concat([df_test[df_test.label == "normal"].sample(4000, random_state=1),
                        df_test[df_test.label != "normal"]])
    for lab, g in sample.groupby("label"):
        ax.scatter(g.temperature, g.sound, s=8 if lab == "normal" else 22, alpha=0.35 if lab == "normal" else 0.9,
                   c=colors[lab], label=lab.replace("_", " "))
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Sound (dB(A))")
    ax.legend(frameon=False, fontsize=10, loc="lower right", markerscale=1.5)
    fig.tight_layout()
    fig.savefig(out / "fig_feature_space.png", dpi=200)
    plt.close(fig)

    # 2) score distribution with threshold
    fig, ax = plt.subplots(figsize=(7, 4))
    y = df_test.is_anomaly.to_numpy()
    bins = np.linspace(0, np.quantile(scores, 0.9995), 80)
    ax.hist(scores[y == 0], bins=bins, color="#9aa5b1", alpha=0.8, label="normal items", density=True)
    ax.hist(scores[y == 1], bins=bins, color="#d64545", alpha=0.7, label="faulty items", density=True)
    ax.axvline(thr, color="black", ls="--", lw=1.5, label="threshold")
    ax.set_xlabel("Anomaly score (robust Mahalanobis distance)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_score_distribution.png", dpi=200)
    plt.close(fig)

    # 3) model comparison
    fig, ax = plt.subplots(figsize=(7, 3.6))
    c = comparison.set_index("detector")
    names = {"zscore": "z-score\n(baseline)", "mahalanobis": "robust\nMahalanobis", "isolation_forest": "Isolation\nForest"}
    xs = np.arange(len(c))
    ax.bar(xs - 0.2, c["val_average_precision"], width=0.4, color="#3b82c4", label="average precision")
    ax.bar(xs + 0.2, c["val_roc_auc"], width=0.4, color="#9aa5b1", label="ROC-AUC")
    for x, v in zip(xs, c["val_average_precision"]):
        ax.text(x - 0.2, v + 0.02, f"{v:.2f}", ha="center", fontsize=11)
    ax.set_xticks(xs, [names[i] for i in c.index])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Validation score")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_model_comparison.png", dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--registry", default=None)
    ap.add_argument("--days", type=float, default=14)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.registry) if args.registry else registry.registry_dir()

    df = SensorGenerator().dataset(args.days)
    train, val, test = split_by_time(df)
    Xtr, Xva, Xte = X_of(train), X_of(val), X_of(test)
    yva, yte = val.is_anomaly.to_numpy(), test.is_anomaly.to_numpy()

    rows = []
    for name, cls in DETECTORS.items():
        det = cls().fit(Xtr)
        s = det.score(Xva)
        rows.append({"detector": name,
                     "val_roc_auc": round(float(roc_auc_score(yva, s)), 4),
                     "val_average_precision": round(float(average_precision_score(yva, s)), 4)})
        print(f"{name:18s} val ROC-AUC={rows[-1]['val_roc_auc']:.3f}  AP={rows[-1]['val_average_precision']:.3f}")
    comparison = pd.DataFrame(rows)
    best = comparison.sort_values("val_average_precision", ascending=False).iloc[0]["detector"]

    det = DETECTORS[best]().fit(Xtr)
    thr = choose_threshold(yva, det.score(Xva))
    test_scores = det.score(Xte)
    test_metrics = evaluate(yte, test_scores, thr, test.label)
    val_metrics = evaluate(yva, det.score(Xva), thr)

    model = build_model(best, Xtr, threshold=thr, metadata={
        "data": {"source": "synthetic generator (iot_anomaly.generator), seed 42",
                 "train_window": [str(train.timestamp.min()), str(train.timestamp.max())]},
        "selection_rule": "highest validation average precision",
        "threshold_rule": f"max F1 on validation with <= {MAX_FALSE_ALARMS_PER_1000:g} false alarms per 1,000 normal items",
        "validation": val_metrics,
        "test": test_metrics,
    })
    version = registry.save(model, root)
    registry.promote(version, root)

    report = {
        "data": {"train": describe(train), "validation": describe(val), "test": describe(test)},
        "comparison": rows,
        "selected": best,
        "threshold_raw": round(thr, 4),
        "validation": val_metrics,
        "test": test_metrics,
        "registered_version": version,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    comparison.to_csv(out / "model_comparison.csv", index=False)
    if not args.no_plots:
        make_plots(test, test_scores, thr, comparison, out)
    print(f"selected={best} threshold={thr:.3f} version={version}")
    print(json.dumps(test_metrics, indent=2))
    return report


if __name__ == "__main__":
    main()
