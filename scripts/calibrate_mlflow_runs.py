"""
Post-hoc Temperature Scaling calibration & comparison for two MLflow runs.
Downloads artifacts from DagsHub MLflow, calibrates probabilities via 5-fold CV
on val_split.csv, generates confidence & reliability plots, and logs results.

Usage:
    python scripts/calibrate_mlflow_runs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from helpers.metrics import compute_all_metrics
from helpers.mlflow import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_TRACKING_URI,
    log_common_context,
    log_metrics,
    log_model_artifacts,
    setup_mlflow,
)

RUNS_TO_COMPARE = [
    {
        "run_id": "d199ec60e2614b5490e7898b3d9ba312",
        "alias": "overconfident_78pct",
        "label": "Baseline Fine-Tuned (78.0%, no smoothing)",
    },
    {
        "run_id": "4e8db8d9c91441498a48e528b0c825a7",
        "alias": "label_smoothed_77_8pct",
        "label": "Label Smoothed (77.8%, smoothing=0.16)",
    },
    {
        "run_id": "ad688b37ea4f46819e4fd0bdae6d03b5",
        "alias": "lora_mdeberta_87_2pct",
        "label": "LoRA mDeBERTa-v3 (87.17%)",
    },

]

CANONICAL_LABELS = ["entailment", "neutral", "contradiction"]


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    one_hot = np.eye(3)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    logits_f64 = np.asarray(logits, dtype=np.float64)

    def loss_fn(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        probs = softmax(logits_f64 / t, axis=1)
        return float(log_loss(y_true, probs, labels=[0, 1, 2]))

    res = minimize(loss_fn, x0=np.array([0.0]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6})
    return float(np.clip(np.exp(res.x[0]), 0.05, 15.0))

def cross_val_temperature_scaling(
    logits: np.ndarray, y_true: np.ndarray, n_splits: int = 5
) -> tuple[float, np.ndarray]:
    """Чесна оцінка калібрації через 5-fold CV + фінальна температура на всьому val."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros_like(logits, dtype=np.float64)
    fold_temps = []

    for train_idx, test_idx in skf.split(logits, y_true):
        t_fold = fit_temperature(logits[train_idx], y_true[train_idx])
        fold_temps.append(t_fold)
        oof_probs[test_idx] = softmax(logits[test_idx] / t_fold, axis=1)

    full_temp = fit_temperature(logits, y_true)
    print(f"  Fold temperatures: {[round(t, 4) for t in fold_temps]} -> Full T = {full_temp:.4f}")
    return full_temp, oof_probs


def find_model_dir(download_root: Path) -> Path:
    for candidate in [download_root / "model", download_root]:
        if candidate.exists() and any(candidate.iterdir()):
            return candidate
    return download_root


@torch.inference_mode()
def get_logits_from_artifact(artifact_root: Path, df: pd.DataFrame, device: str) -> np.ndarray:
    model_dir = find_model_dir(artifact_root)
    files = list(model_dir.rglob("*"))
    file_names = {f.name for f in files}

    # Варіант 1: HuggingFace / PEFT модель
    if "config.json" in file_names or "adapter_config.json" in file_names:
        hf_dir = next(
            f.parent for f in files if f.name in {"config.json", "adapter_config.json"}
        )
        if (hf_dir / "adapter_config.json").exists():
            from peft import PeftConfig, PeftModel

            peft_cfg = PeftConfig.from_pretrained(hf_dir)
            base = AutoModelForSequenceClassification.from_pretrained(
                peft_cfg.base_model_name_or_path, num_labels=3
            )
            model = PeftModel.from_pretrained(base, hf_dir)
            tokenizer = AutoTokenizer.from_pretrained(
                hf_dir if (hf_dir / "tokenizer_config.json").exists() else peft_cfg.base_model_name_or_path
            )
        else:
            model = AutoModelForSequenceClassification.from_pretrained(hf_dir)
            tokenizer = AutoTokenizer.from_pretrained(hf_dir)

        model.to(device).eval()
        premises = df["premise"].astype(str).tolist()
        hypotheses = df["hypothesis"].astype(str).tolist()
        all_logits = []
        batch_size = 32
        for i in tqdm(range(0, len(df), batch_size), desc=f"Inference ({hf_dir.name})"):
            enc = tokenizer(
                premises[i : i + batch_size],
                hypotheses[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            all_logits.append(model(**enc).logits.cpu().numpy())
        return np.vstack(all_logits)

    # Варіант 2: Sklearn / Joblib пайплайн
    joblib_files = [f for f in files if f.suffix == ".joblib"]
    if joblib_files:
        model_file = next((f for f in joblib_files if "model" in f.name), joblib_files[0])
        clf = joblib.load(model_file)
        if hasattr(clf, "decision_function"):
            return np.asarray(clf.decision_function(df), dtype=np.float64)
        probs = np.clip(np.asarray(clf.predict_proba(df), dtype=np.float64), 1e-7, 1.0)
        return np.log(probs)

    raise RuntimeError(f"Unsupported model artifact format in {artifact_root}: {sorted(file_names)}")


def plot_confidence_comparison(
    probs_before: np.ndarray,
    probs_after: np.ndarray,
    y_true: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    from scipy.stats import gaussian_kde

    x_grid = np.linspace(0.3, 1.0, 300)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)

    for ax, probs, subtitle in [
        (axes[0], probs_before, "Before Calibration (T = 1.0)"),
        (axes[1], probs_after, "After Temperature Scaling"),
    ]:
        conf = np.max(probs, axis=1)
        correct = np.argmax(probs, axis=1) == y_true

        for mask, color, label in [
            (correct, "green", "Correct"),
            (~correct, "red", "Incorrect"),
        ]:
            vals = conf[mask]
            if len(vals) > 1:
                kde = gaussian_kde(vals, bw_method=0.2)
                y_grid = kde(x_grid)
                ax.plot(x_grid, y_grid, color=color, linewidth=1.5, label=label)
                ax.fill_between(x_grid, y_grid, color=color, alpha=0.35)

        ax.set_xlim(0.3, 1.0)
        ax.set_xlabel("Max Softmax Probability")
        ax.set_ylabel("Density")
        ax.set_title(subtitle)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_reliability_diagram(
    probs_before: np.ndarray,
    probs_after: np.ndarray,
    y_true: np.ndarray,
    title: str,
    save_path: Path,
    n_bins: int = 10,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

    for probs, label, color in [
        (probs_before, "Before Calibration", "#d9534f"),
        (probs_after, "After Temperature Scaling", "#2b8cbe"),
    ]:
        conf = np.max(probs, axis=1)
        acc = (np.argmax(probs, axis=1) == y_true).astype(float)
        bins = np.linspace(0.3, 1.0, n_bins + 1)
        bin_confs, bin_accs = [], []
        for low, high in zip(bins[:-1], bins[1:]):
            mask = (conf > low) & (conf <= high)
            if np.any(mask):
                bin_confs.append(np.mean(conf[mask]))
                bin_accs.append(np.mean(acc[mask]))
        ax.plot(bin_confs, bin_accs, "o-", color=color, linewidth=2, label=label)

    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    setup_mlflow(DEFAULT_TRACKING_URI, DEFAULT_EXPERIMENT_NAME, require_credentials=True)
    client = MlflowClient()

    val_df = pd.read_csv("data/processed/val_split.csv")
    y_true = val_df["label"].astype(int).to_numpy()

    out_root = Path("artifacts/calibration_comparison")
    out_root.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for item in RUNS_TO_COMPARE:
        run_id = item["run_id"]
        alias = item["alias"]
        print(f"\n=== Processing {item['label']} (run_id={run_id}) ===")

        dl_dir = out_root / f"dl_{alias}"
        dl_dir.mkdir(parents=True, exist_ok=True)
        local_artifacts = Path(client.download_artifacts(run_id, "", dst_path=str(dl_dir)))

        logits = np.asarray(get_logits_from_artifact(local_artifacts, val_df, device=device), dtype=np.float64)
        probs_before = softmax(logits, axis=1)
        best_temp, probs_after_oof = cross_val_temperature_scaling(logits, y_true, n_splits=5)
        probs_after_full = softmax(logits / best_temp, axis=1)

        y_pred = np.argmax(probs_after_full, axis=1)
        team_metrics = compute_all_metrics(val_df, y_pred)

        ll_before = float(log_loss(y_true, probs_before, labels=[0, 1, 2]))
        ll_after = float(log_loss(y_true, probs_after_oof, labels=[0, 1, 2]))
        ece_before = compute_ece(probs_before, y_true)
        ece_after = compute_ece(probs_after_oof, y_true)
        brier_before = compute_multiclass_brier(probs_before, y_true)
        brier_after = compute_multiclass_brier(probs_after_oof, y_true)

        conf_plot = out_root / f"confidence_{alias}.png"
        rel_plot = out_root / f"reliability_{alias}.png"
        plot_confidence_comparison(
            probs_before, probs_after_oof, y_true, f"Confidence: {item['label']}", conf_plot
        )
        plot_reliability_diagram(
            probs_before, probs_after_oof, y_true, f"Reliability: {item['label']}", rel_plot
        )

        cal_payload = {
            "source_run_id": run_id,
            "alias": alias,
            "optimal_temperature": round(best_temp, 6),
            "accuracy": round(team_metrics["accuracy"], 4),
            "f1_macro": round(team_metrics["f1_macro"], 4),
            "log_loss_before": round(ll_before, 4),
            "log_loss_after_cv": round(ll_after, 4),
            "ece_before": round(ece_before, 4),
            "ece_after_cv": round(ece_after, 4),
            "brier_before": round(brier_before, 4),
            "brier_after_cv": round(brier_after, 4),
        }
        cal_json = out_root / f"calibration_{alias}.json"
        cal_json.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

        with mlflow.start_run(run_name=f"calibrated_{alias}"):
            mlflow.set_tag("stage", "post_hoc_calibration")
            mlflow.set_tag("source_run_id", run_id)
            log_common_context()
            mlflow.log_params(
                {
                    "source_run_id": run_id,
                    "candidate_alias": alias,
                    "calibration_method": "temperature_scaling_5fold_cv",
                    "optimal_temperature": round(best_temp, 6),
                }
            )
            log_metrics(team_metrics)
            mlflow.log_metrics(
                {
                    "optimal_temperature": best_temp,
                    "log_loss_before": ll_before,
                    "log_loss_after": ll_after,
                    "ece_before": ece_before,
                    "ece_after": ece_after,
                    "brier_before": brier_before,
                    "brier_after": brier_after,
                }
            )
            mlflow.log_artifact(str(conf_plot), artifact_path="plots")
            mlflow.log_artifact(str(rel_plot), artifact_path="plots")

            # Упаковуємо вихідну модель + calibration.json в єдиний пакет для деплою
            model_pkg_dir = find_model_dir(local_artifacts)
            log_model_artifacts(
                artifacts={
                    "model_files": model_pkg_dir,
                    "calibration.json": cal_json,
                },
                metadata=cal_payload,
                artifact_path="model",
            )

        summary_rows.append(cal_payload)

    summary_df = pd.DataFrame(summary_rows)
    print("\n=== Calibration Comparison Summary ===")
    print(summary_df.to_markdown(index=False))


if __name__ == "__main__":
  main()