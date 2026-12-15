"""Search boosting parameters on aptamer-grouped folds, then fit one model per alphabet.

The test tables are used once, after the parameters are chosen.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from binding import feature_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARTICLE = Path(r"D:\codes\Article\GAN")
OUT = Path(__file__).resolve().parent / "weights"
REPORT = ROOT / "docs" / "binding_report.json"

GRID = [
    {
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "l2_regularization": l2_regularization,
        "max_iter": 250,
    }
    for learning_rate in (0.05, 0.1)
    for max_depth in (3, 6, None)
    for min_samples_leaf in (10, 40)
    for l2_regularization in (0.0, 1.0)
]


def load_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.dropna(subset=["apt_seq", "target_seq", "label"]).copy()
    frame["apt_seq"] = frame["apt_seq"].astype(str)
    frame["target_seq"] = frame["target_seq"].astype(str)
    frame["label"] = frame["label"].astype(int)
    return frame


def sample_weight(labels: np.ndarray) -> np.ndarray:
    positive = max(int((labels == 1).sum()), 1)
    negative = max(int((labels == 0).sum()), 1)
    weight = np.ones(len(labels), dtype=np.float64)
    weight[labels == 1] = negative / positive
    return weight


def make_booster(params: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        random_state=42,
        early_stopping=False,
        **params,
    )


def oof_scores(matrix: np.ndarray, labels: np.ndarray, groups: np.ndarray, params: dict) -> np.ndarray:
    n_splits = min(5, len(np.unique(groups)))
    folder = GroupKFold(n_splits=n_splits)
    scores = np.zeros(len(labels), dtype=np.float64)
    for train_index, test_index in folder.split(matrix, labels, groups):
        model = make_booster(params)
        model.fit(
            matrix[train_index],
            labels[train_index],
            sample_weight=sample_weight(labels[train_index]),
        )
        scores[test_index] = model.predict_proba(matrix[test_index])[:, 1]
    return scores


def baseline_oof(matrix: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    simple = matrix[:, -3:]
    n_splits = min(5, len(np.unique(groups)))
    folder = GroupKFold(n_splits=n_splits)
    scores = np.zeros(len(labels), dtype=np.float64)
    for train_index, test_index in folder.split(simple, labels, groups):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
        )
        model.fit(simple[train_index], labels[train_index])
        scores[test_index] = model.predict_proba(simple[test_index])[:, 1]
    return scores


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 49)))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        value = f1_score(labels, scores >= threshold, zero_division=0)
        if value > best_f1:
            best_f1 = float(value)
            best_threshold = float(threshold)
    return best_threshold


def proteins_with_both_labels(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame.groupby("target_seq")["label"].agg(["sum", "count"])
    keep = counts[(counts["sum"] > 0) & (counts["sum"] < counts["count"])].index
    return frame[frame["target_seq"].isin(keep)].reset_index(drop=True)


def best_accuracy_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 49)))
    best_threshold = 0.5
    best_accuracy = -1.0
    for threshold in candidates:
        value = accuracy_score(labels, scores >= threshold)
        if value > best_accuracy:
            best_accuracy = float(value)
            best_threshold = float(threshold)
    return best_threshold


def classification_report(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 3),
        "average_precision": round(float(average_precision_score(labels, scores)), 3),
        "accuracy": round(float(accuracy_score(labels, predicted)), 3),
        "precision": round(float(precision_score(labels, predicted, zero_division=0)), 3),
        "recall": round(float(recall_score(labels, predicted, zero_division=0)), 3),
        "f1": round(float(f1_score(labels, predicted, zero_division=0)), 3),
    }


def majority_accuracy(labels: np.ndarray) -> float:
    majority = max(int((labels == 0).sum()), int((labels == 1).sum())) / len(labels)
    return round(float(majority), 3)


def train_one(alphabet: str, mixed_proteins_only: bool = False) -> dict:
    train = load_table(ROOT / "Aptamer-Generation" / "data" / f"train_{alphabet}_dataset.csv")
    test = load_table(ARTICLE / f"test_{alphabet}_dataset.csv")
    if mixed_proteins_only:
        train = proteins_with_both_labels(train)
    labels = train["label"].to_numpy()
    matrix = feature_matrix(train["apt_seq"].tolist(), train["target_seq"].tolist(), alphabet)
    aptamer_groups = train["apt_seq"].to_numpy()
    print(f"{alphabet}: searching {len(GRID)} settings", flush=True)
    ranked = []
    best_scores = None
    best_auc = -1.0
    best_params = None
    for index, params in enumerate(GRID, start=1):
        scores = oof_scores(matrix, labels, aptamer_groups, params)
        auc = float(roc_auc_score(labels, scores))
        average_precision = float(average_precision_score(labels, scores))
        ranked.append(
            {
                "params": params,
                "oof_roc_auc": round(auc, 3),
                "oof_average_precision": round(average_precision, 3),
            }
        )
        if auc > best_auc:
            best_auc = auc
            best_params = params
            best_scores = scores
        print(f"  {index}/{len(GRID)} auc {auc:.3f}", flush=True)
    ranked.sort(key=lambda row: row["oof_roc_auc"], reverse=True)
    if mixed_proteins_only:
        threshold = best_f1_threshold(labels, best_scores)
    else:
        threshold = best_accuracy_threshold(labels, best_scores)
    protein_scores = oof_scores(matrix, labels, train["target_seq"].to_numpy(), best_params)
    simple_scores = baseline_oof(matrix, labels, aptamer_groups)
    simple_threshold = best_accuracy_threshold(labels, simple_scores)
    model = make_booster(best_params)
    model.fit(matrix, labels, sample_weight=sample_weight(labels))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"binding_{alphabet}.joblib"
    joblib.dump(
        {"model": model, "alphabet": alphabet, "threshold": threshold, "params": best_params},
        path,
    )
    test_labels = test["label"].to_numpy()
    test_scores = model.predict_proba(
        feature_matrix(test["apt_seq"].tolist(), test["target_seq"].tolist(), alphabet)
    )[:, 1]
    fresh = ~test["apt_seq"].isin(set(train["apt_seq"]))
    report = {
        "alphabet": alphabet,
        "train_rows": int(len(train)),
        "train_positives": int(labels.sum()),
        "mixed_proteins_only": mixed_proteins_only,
        "features": "k-mer 1-4, amino-acid composition, aptamer length, GC, protein length",
        "chosen_params": best_params,
        "top_settings": [
            {
                "learning_rate": row["params"]["learning_rate"],
                "max_depth": row["params"]["max_depth"],
                "min_samples_leaf": row["params"]["min_samples_leaf"],
                "l2_regularization": row["params"]["l2_regularization"],
                "oof_roc_auc": row["oof_roc_auc"],
                "oof_average_precision": row["oof_average_precision"],
            }
            for row in ranked[:5]
        ],
        "oof_by_aptamer": classification_report(labels, best_scores, threshold),
        "oof_by_aptamer_at_0_5": classification_report(labels, best_scores, 0.5),
        "length_gc_baseline_by_aptamer": classification_report(labels, simple_scores, simple_threshold),
        "oof_by_protein": classification_report(labels, protein_scores, threshold),
        "train_majority_accuracy": majority_accuracy(labels),
        "test": classification_report(test_labels, test_scores, threshold),
        "test_majority_accuracy": majority_accuracy(test_labels),
        "model_path": str(path.relative_to(ROOT)).replace("\\", "/"),
    }
    known = test["target_seq"].isin(set(train["target_seq"])).to_numpy()
    if known.any() and len(set(test_labels[known])) == 2:
        report["test_on_train_proteins"] = classification_report(
            test_labels[known], test_scores[known], threshold
        )
        report["test_on_train_proteins_rows"] = int(known.sum())
        report["test_on_train_proteins_majority_accuracy"] = majority_accuracy(test_labels[known])
    mixed_test = proteins_with_both_labels(test)
    if len(mixed_test) and mixed_test["label"].nunique() == 2:
        mixed_mask = test["target_seq"].isin(set(mixed_test["target_seq"])).to_numpy()
        report["test_mixed_proteins"] = classification_report(test_labels[mixed_mask], test_scores[mixed_mask], threshold)
        report["test_mixed_majority_accuracy"] = majority_accuracy(test_labels[mixed_mask])
    if fresh.any() and test.loc[fresh, "label"].nunique() == 2:
        report["test_new_aptamer"] = classification_report(
            test_labels[fresh.to_numpy()],
            test_scores[fresh.to_numpy()],
            threshold,
        )
    return report


def main() -> None:
    report = {"selection": "max ROC AUC on 5-fold GroupKFold by aptamer", "grid_size": len(GRID)}
    report["dna"] = train_one("dna")
    report["rna"] = train_one("rna")
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {
        alphabet: {
            "params": report[alphabet]["chosen_params"],
            "oof": report[alphabet]["oof_by_aptamer"],
            "baseline": report[alphabet]["length_gc_baseline_by_aptamer"],
            "test": report[alphabet]["test"],
            "test_new_aptamer": report[alphabet].get("test_new_aptamer"),
        }
        for alphabet in ("dna", "rna")
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "rna-mixed":
        rna = train_one("rna", mixed_proteins_only=True)
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        report["rna"] = rna
        report["rna_note"] = "trained only on proteins that have both labels"
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(rna, ensure_ascii=False, indent=2))
    else:
        main()
