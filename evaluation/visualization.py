import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from data.preprocessing import SUPERCLASSES

ECG_LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]


def plot_roc_curves(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None,
    save_path: str = None,
    title: str = "ROC Curves",
):
    """Plot ROC curves for each class plus macro-average.

    Args:
        y_true: (N, C) ground truth.
        y_pred: (N, C) predictions.
        class_names: List of class names.
        save_path: Path to save the figure.
        title: Plot title.
    """
    if class_names is None:
        class_names = SUPERCLASSES
    n_classes = y_true.shape[1]

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.Set1(np.linspace(0, 1, n_classes))

    # Per-class ROC
    for i, (name, color) in enumerate(zip(class_names, colors)):
        if y_true[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred[:, i])
        auc_val = roc_auc_score(y_true[:, i], y_pred[:, i])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc_val:.3f})")

    # Macro-average
    all_fpr = np.unique(np.concatenate([
        roc_curve(y_true[:, i], y_pred[:, i])[0]
        for i in range(n_classes)
        if y_true[:, i].sum() > 0
    ]))
    mean_tpr = np.zeros_like(all_fpr)
    count = 0
    for i in range(n_classes):
        if y_true[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
        count += 1
    mean_tpr /= max(count, 1)
    macro_auc_val = roc_auc_score(y_true, y_pred, average="macro", multi_class="ovr")
    ax.plot(all_fpr, mean_tpr, "k--", lw=3, label=f"Macro-avg (AUC={macro_auc_val:.3f})")

    # Diagonal
    ax.plot([0, 1], [0, 1], "gray", ls=":", lw=1, alpha=0.5)

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"ROC curves saved to {save_path}")
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred_binary: np.ndarray,
    class_names: List[str] = None,
    save_path: str = None,
    title: str = "Confusion Matrix",
):
    """Plot per-class confusion matrix for multi-label classification.

    Shows a separate 2×2 confusion matrix for each class.

    Args:
        y_true: (N, C) binary ground truth.
        y_pred_binary: (N, C) binary predictions.
        class_names: List of class names.
        save_path: Path to save the figure.
    """
    if class_names is None:
        class_names = SUPERCLASSES
    n_classes = y_true.shape[1]

    fig, axes = plt.subplots(1, n_classes, figsize=(4 * n_classes, 4))
    if n_classes == 1:
        axes = [axes]

    for i, (name, ax) in enumerate(zip(class_names, axes)):
        cm = confusion_matrix(y_true[:, i], y_pred_binary[:, i])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name}")

    if title:
        plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_training_curves(
    history: Dict[str, list],
    save_path: str = None,
    title: str = "Training Curves",
):
    """Plot training and validation loss + AUC curves.

    Args:
        history: Dict with 'epoch', 'train_loss', 'val_loss', 'val_macro_auc' lists.
        save_path: Path to save the figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = history["epoch"]

    # Loss
    ax1.plot(epochs, history["train_loss"], "b-", label="Train Loss", lw=2)
    ax1.plot(epochs, history["val_loss"], "r-", label="Val Loss", lw=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # AUC
    ax2.plot(epochs, history["val_macro_auc"], "g-", label="Val Macro AUC", lw=2)
    best_epoch = epochs[np.argmax(history["val_macro_auc"])]
    best_auc = max(history["val_macro_auc"])
    ax2.axvline(best_epoch, color="gray", ls="--", alpha=0.5, label=f"Best: {best_auc:.4f} @ E{best_epoch}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro AUC")
    ax2.set_title("Validation AUC")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved to {save_path}")
    plt.close()


def plot_class_performance(
    per_class_metrics: Dict[str, float],
    metric_name: str = "AUC",
    save_path: str = None,
    title: str = "Per-Class Performance",
):
    """Bar chart of per-class metric values.

    Args:
        per_class_metrics: Dict mapping class_name → value.
        metric_name: Name of the metric (for y-axis label).
        save_path: Path to save.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    classes = list(per_class_metrics.keys())
    values = list(per_class_metrics.values())
    colors = plt.cm.Set2(np.linspace(0, 1, len(classes)))

    bars = ax.bar(classes, values, color=colors, edgecolor="black", lw=0.5)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", fontsize=10)

    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_ylim([0, 1.05])
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Class performance chart saved to {save_path}")
    plt.close()


def generate_all_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_binary: np.ndarray,
    history: Dict[str, list],
    per_class_auc_dict: Dict[str, float],
    output_dir: str,
    model_name: str = "model",
):
    """Generate all visualization plots.

    Args:
        y_true: Ground truth labels.
        y_pred: Prediction probabilities.
        y_pred_binary: Binarized predictions.
        history: Training history dict.
        per_class_auc_dict: Per-class AUC values.
        output_dir: Base output directory.
        model_name: Model name for titles.
    """
    os.makedirs(output_dir, exist_ok=True)

    plot_roc_curves(
        y_true, y_pred,
        save_path=os.path.join(output_dir, f"{model_name}_roc_curves.png"),
        title=f"ROC Curves — {model_name}",
    )

    plot_confusion_matrix(
        y_true, y_pred_binary,
        save_path=os.path.join(output_dir, f"{model_name}_confusion_matrix.png"),
        title=None,
    )

    if history:
        plot_training_curves(
            history,
            save_path=os.path.join(output_dir, f"{model_name}_training_curves.png"),
            title=f"Training Curves — {model_name}",
        )

    plot_class_performance(
        per_class_auc_dict,
        metric_name="AUC",
        save_path=os.path.join(output_dir, f"{model_name}_class_performance.png"),
        title=f"Per-Class AUC — {model_name}",
    )


def plot_gradcam_overlay(
    signal: np.ndarray,
    gradcam_heatmap: np.ndarray,
    class_names: List[str] = None,
    lead_index: int = 1,
    sampling_rate: int = 100,
    save_path: str = None,
    title: str = "Grad-CAM Overlay",
):
    """Overlay Grad-CAM heatmaps for each class on an ECG lead.

    Args:
        signal: (12, L) single ECG signal.
        gradcam_heatmap: (n_classes, L) Grad-CAM heatmaps per class.
        class_names: Superclass names.
        lead_index: Which lead to display (default: 1 = Lead II).
        sampling_rate: Hz.
        save_path: Path to save.
        title: Plot title.
    """
    if class_names is None:
        class_names = SUPERCLASSES

    if signal.ndim == 2 and signal.shape[0] != 12:
        signal = signal.T

    n_classes = gradcam_heatmap.shape[0]
    L = signal.shape[1]
    time = np.arange(L) / sampling_rate
    sig = signal[lead_index]
    lead_name = ECG_LEAD_NAMES[lead_index]

    fig, axes = plt.subplots(n_classes, 1, figsize=(14, 2.5 * n_classes), sharex=True)
    if n_classes == 1:
        axes = [axes]

    colors = plt.cm.Set1(np.linspace(0, 1, n_classes))

    for ax, ci, color in zip(axes, range(n_classes), colors):
        cam = gradcam_heatmap[ci]

        # Background heatmap
        for t in range(L - 1):
            ax.axvspan(
                time[t], time[t + 1],
                alpha=cam[t] * 0.6,
                color=color,
                linewidth=0,
            )

        ax.plot(time, sig, "k-", lw=0.8, alpha=0.9)
        ax.set_ylabel(f"{class_names[ci]}", fontsize=10, fontweight="bold")
        ax.set_xlim([time[0], time[-1]])
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Time (s)", fontsize=12)
    plt.suptitle(f"{title} — Lead {lead_name}", fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Grad-CAM overlay saved to {save_path}")
    plt.close()


def plot_combined_interpretability(
    signal: np.ndarray,
    lead_attn: np.ndarray,
    temporal_attn: np.ndarray,
    gradcam_heatmap: np.ndarray,
    class_names: List[str] = None,
    sampling_rate: int = 100,
    save_path: str = None,
    title: str = "Multi-Level Interpretability",
):
    """Combined 3-panel interpretability figure for a single sample.

    Panel 1: Lead attention bar chart
    Panel 2: Temporal attention overlay on Lead II
    Panel 3: Grad-CAM overlay (predicted class) on Lead II

    Args:
        signal: (12, L) ECG signal.
        lead_attn: (12,) lead attention weights.
        temporal_attn: (L,) temporal attention weights.
        gradcam_heatmap: (n_classes, L) or (L,) Grad-CAM heatmap.
        class_names: Superclass names.
        sampling_rate: Hz.
        save_path: Path to save.
        title: Plot title.
    """
    if class_names is None:
        class_names = SUPERCLASSES

    if signal.ndim == 2 and signal.shape[0] != 12:
        signal = signal.T

    L = signal.shape[1]
    time = np.arange(L) / sampling_rate
    sig_lead2 = signal[1]  # Lead II

    if temporal_attn.ndim > 1:
        temporal_attn = temporal_attn.squeeze()
    if gradcam_heatmap.ndim > 1:
        gradcam_heatmap = gradcam_heatmap.mean(axis=0)  # Average across classes

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1.5, 1.5], hspace=0.35)

    # Panel 1: Lead Attention
    ax1 = fig.add_subplot(gs[0])
    colors_lead = plt.cm.YlOrRd(lead_attn / lead_attn.max())
    bars = ax1.bar(ECG_LEAD_NAMES, lead_attn, color=colors_lead, edgecolor="black", lw=0.5)
    for bar, val in zip(bars, lead_attn):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                 f"{val:.3f}", ha="center", fontsize=8)
    ax1.set_ylabel("Attention Weight", fontsize=10)
    ax1.set_title("(a) Lead Attention", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: Temporal Attention on Lead II
    ax2 = fig.add_subplot(gs[1])
    attn_norm = (temporal_attn - temporal_attn.min()) / (temporal_attn.max() - temporal_attn.min() + 1e-8)
    for t in range(L - 1):
        ax2.axvspan(time[t], time[t + 1], alpha=attn_norm[t] * 0.6,
                     color="orangered", linewidth=0)
    ax2.plot(time, sig_lead2, "k-", lw=0.8)
    ax2.set_ylabel("Lead II", fontsize=10)
    ax2.set_title("(b) Temporal Attention", fontsize=12, fontweight="bold")
    ax2.set_xlim([time[0], time[-1]])
    ax2.grid(alpha=0.2)

    # Panel 3: Grad-CAM on Lead II
    ax3 = fig.add_subplot(gs[2])
    for t in range(L - 1):
        ax3.axvspan(time[t], time[t + 1], alpha=gradcam_heatmap[t] * 0.6,
                     color="dodgerblue", linewidth=0)
    ax3.plot(time, sig_lead2, "k-", lw=0.8)
    ax3.set_ylabel("Lead II", fontsize=10)
    ax3.set_xlabel("Time (s)", fontsize=10)
    ax3.set_title("(c) Grad-CAM", fontsize=12, fontweight="bold")
    ax3.set_xlim([time[0], time[-1]])
    ax3.grid(alpha=0.2)

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Combined interpretability figure saved to {save_path}")
    plt.close()
