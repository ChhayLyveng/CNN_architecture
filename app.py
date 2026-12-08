"""Professional Streamlit dashboard & classifier for Food-101 (20-class subset)."""

from pathlib import Path
import time

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
RESULTS_CSV = APP_DIR / "tp6_food101_results.csv"

CLASSES = [
    "apple_pie",
    "baby_back_ribs",
    "baklava",
    "beef_carpaccio",
    "beef_tartare",
    "beet_salad",
    "beignets",
    "bibimbap",
    "bread_pudding",
    "breakfast_burrito",
    "bruschetta",
    "caesar_salad",
    "cannoli",
    "caprese_salad",
    "carrot_cake",
    "ceviche",
    "cheese_plate",
    "cheesecake",
    "chicken_curry",
    "chicken_quesadilla",
]

STRATEGY_COLORS = {
    "Fine-Tuning": "#2563EB",
    "Feature Extraction": "#0D9488",
    "Scratch": "#DC2626",
    "Other": "#64748B",
}

METRIC_PALETTE = {
    "accuracy_train_%": ("Train Accuracy", "#94A3B8"),
    "accuracy_%": ("Test Accuracy", "#2563EB"),
    "precision_test%": ("Test Precision", "#0D9488"),
    "recall_test%": ("Test Recall", "#7C3AED"),
    "f1_score_test%": ("Test F1-Score", "#D97706"),
}

TEST_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def _build_alexnet(num_classes: int) -> nn.Module:
    return models.alexnet(weights=None, num_classes=num_classes)


def _build_resnet50(num_classes: int) -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _build_efficientnet_b0(num_classes: int) -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


MODEL_SPECS = {
    "ResNet-50 (fine-tuning)": {
        "checkpoint": "tp6_food101_ResNet-50_fine-tuning.pt",
        "builder": _build_resnet50,
    },
    "EfficientNet-B0 (fine-tuning)": {
        "checkpoint": "tp6_food101_EfficientNet-B0_fine-tuning.pt",
        "builder": _build_efficientnet_b0,
    },
    "ResNet-50 (feature extraction)": {
        "checkpoint": "tp6_food101_ResNet-50_feature_extraction.pt",
        "builder": _build_resnet50,
    },
    "EfficientNet-B0 (feature extraction)": {
        "checkpoint": "tp6_food101_EfficientNet-B0_feature_extraction.pt",
        "builder": _build_efficientnet_b0,
    },
    "AlexNet (scratch)": {
        "checkpoint": "tp6_food101_AlexNet_scratch.pt",
        "builder": _build_alexnet,
    },
}


def format_class_name(label: str) -> str:
    """Convert a snake_case Food-101 label into a readable title."""
    return label.replace("_", " ").title()


def parse_model_metadata(model_name: str) -> tuple[str, str]:
    """Extract architecture family and training strategy from a model label."""
    if "(" in model_name and model_name.endswith(")"):
        arch, raw_strategy = model_name[:-1].split("(", maxsplit=1)
        return arch.strip(), raw_strategy.strip().title()
    return model_name, "Other"


def apply_custom_styles() -> None:
    """Inject refined CSS styling compatible with both light and dark themes."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.12), rgba(13, 148, 136, 0.10));
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 14px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            opacity: 0.86;
            margin: 0;
            line-height: 1.5;
        }
        .kpi-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.72;
            margin-bottom: 0.25rem;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.8rem;
            opacity: 0.78;
            margin-top: 0.25rem;
        }
        .pred-card {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.11), rgba(13, 148, 136, 0.08));
            border: 1px solid rgba(37, 99, 235, 0.35);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }
        .pred-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.75;
            font-weight: 600;
        }
        .pred-class {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0.15rem 0;
        }
        .pill-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.5rem;
        }
        .class-pill {
            display: inline-block;
            padding: 0.26rem 0.62rem;
            border-radius: 999px;
            font-size: 0.8rem;
            background: rgba(148, 163, 184, 0.13);
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        .section-caption {
            font-size: 0.88rem;
            opacity: 0.78;
            margin-top: -0.3rem;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_benchmark_results() -> pd.DataFrame | None:
    """Load saved benchmark metrics from CSV and enrich with architecture/strategy metadata."""
    if not RESULTS_CSV.exists():
        return None
    df = pd.read_csv(RESULTS_CSV)
    parsed = df["model"].apply(parse_model_metadata)
    df["architecture"] = parsed.apply(lambda item: item[0])
    df["strategy"] = parsed.apply(lambda item: item[1])
    df["overfit_gap_%"] = (df["accuracy_train_%"] - df["accuracy_%"]).round(2)
    return df.set_index("model", drop=False)


@st.cache_resource
def load_model(model_name: str, device: str) -> nn.Module:
    """Instantiate model architecture, load trained weights, and set eval mode."""
    spec = MODEL_SPECS[model_name]
    checkpoint_path = APP_DIR / spec["checkpoint"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = spec["builder"](len(CLASSES))
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_image(
    model: nn.Module, image: Image.Image, device: str, top_k: int = 5
) -> tuple[list[tuple[str, float]], float]:
    """Run preprocessing and return top-k (class_name, probability) predictions and latency (ms)."""
    rgb_image = image.convert("RGB")
    tensor = TEST_TRANSFORM(rgb_image).unsqueeze(0).to(device)
    start_time = time.perf_counter()
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(CLASSES)))
    results = [
        (CLASSES[idx.item()], prob.item())
        for idx, prob in zip(top_indices, top_probs)
    ]
    return results, elapsed_ms


def _style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    """Apply clean publication-grade styling to a matplotlib Axes."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9.5)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.65, color="#CBD5E1")
    ax.set_axisbelow(True)


def plot_top_k_predictions(predictions: list[tuple[str, float]]) -> plt.Figure:
    """Create a horizontal bar chart of top-k class probabilities."""
    labels = [format_class_name(label) for label, _ in reversed(predictions)]
    scores = [prob * 100.0 for _, prob in reversed(predictions)]
    colors = ["#93C5FD"] * (len(scores) - 1) + ["#2563EB"]

    fig, ax = plt.subplots(figsize=(6.8, max(2.8, 0.5 * len(scores) + 0.9)), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, scores, color=colors, height=0.62, edgecolor="none")
    _style_axes(ax, grid_axis="x")

    max_score = max(scores) if scores else 100.0
    ax.set_xlim(0, min(108.0, max(15.0, max_score * 1.18)))
    ax.set_xlabel("Confidence (%)", fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_title("Top-K Class Probabilities", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + max_score * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if score == max_score else "normal",
            color="#0F172A",
        )

    fig.tight_layout()
    return fig


def plot_performance_comparison(
    df: pd.DataFrame, selected_metrics: list[str], highlight_model: str | None = None
) -> plt.Figure:
    """Plot a grouped bar chart comparing selected accuracy/F1 metrics across models."""
    ordered = df.sort_values("accuracy_%", ascending=True)
    models_list = ordered["model"].tolist()
    y = np.arange(len(models_list))
    n_metrics = len(selected_metrics)
    bar_height = min(0.24, 0.78 / max(1, n_metrics))

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.95 * len(models_list) + 1.2)), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    _style_axes(ax, grid_axis="x")

    for idx, metric_col in enumerate(selected_metrics):
        label, color = METRIC_PALETTE[metric_col]
        offset = (idx - (n_metrics - 1) / 2) * bar_height
        values = ordered[metric_col].to_numpy()
        bars = ax.barh(
            y + offset,
            values,
            height=bar_height * 0.92,
            label=label,
            color=color,
            alpha=0.92,
        )
        for bar, val in zip(bars, values):
            ax.text(
                val + 0.6,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=8,
                color="#1E293B",
            )

    ax.set_yticks(y)
    yticklabels = [
        f"★ {name}" if name == highlight_model else name
        for name in models_list
    ]
    ax.set_yticklabels(yticklabels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Score (%)", fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_title(
        "Model Classification Metrics Comparison",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=min(5, n_metrics),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout()
    return fig


def plot_generalization_gap(df: pd.DataFrame) -> plt.Figure:
    """Plot a dumbbell chart showing Train vs Test accuracy and generalization gap."""
    ordered = df.sort_values("accuracy_%", ascending=True)
    y = np.arange(len(ordered))

    fig, ax = plt.subplots(figsize=(8.8, max(3.6, 0.72 * len(ordered) + 1.1)), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    _style_axes(ax, grid_axis="x")

    for idx, (_, row) in enumerate(ordered.iterrows()):
        train_acc = row["accuracy_train_%"]
        test_acc = row["accuracy_%"]
        gap = row["overfit_gap_%"]
        ax.plot([test_acc, train_acc], [idx, idx], color="#94A3B8", linewidth=2.2, zorder=2)

        mid = (train_acc + test_acc) / 2
        gap_text = f"{gap:+.2f} pp"
        ax.text(
            mid,
            idx + 0.16,
            gap_text,
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#475569",
            fontweight="bold",
        )

    ax.scatter(
        ordered["accuracy_train_%"],
        y,
        color="#F59E0B",
        s=95,
        zorder=3,
        label="Train Accuracy (%)",
        edgecolors="#FFFFFF",
        linewidth=1.2,
    )
    ax.scatter(
        ordered["accuracy_%"],
        y,
        color="#2563EB",
        s=95,
        zorder=4,
        label="Test Accuracy (%)",
        edgecolors="#FFFFFF",
        linewidth=1.2,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(ordered["model"], fontsize=9.5, fontweight="bold")
    ax.set_xlim(40, 104)
    ax.set_xlabel("Accuracy (%)", fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_title(
        "Train vs. Test Accuracy & Generalization Gap",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=9)
    fig.tight_layout()
    return fig


def plot_efficiency_tradeoff(df: pd.DataFrame, highlight_model: str | None = None) -> plt.Figure:
    """Create a bubble chart of CPU inference latency vs. test accuracy sized by total params."""
    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    _style_axes(ax, grid_axis="both")

    for _, row in df.iterrows():
        strategy = row["strategy"]
        color = STRATEGY_COLORS.get(strategy, "#64748B")
        size = max(110.0, float(row["total_params_M"]) * 18.0)
        is_selected = row["model"] == highlight_model

        ax.scatter(
            row["cpu_ms_per_image"],
            row["accuracy_%"],
            s=size,
            color=color,
            alpha=0.82,
            edgecolors="#0F172A" if is_selected else "#FFFFFF",
            linewidths=2.4 if is_selected else 1.4,
            zorder=4 if is_selected else 3,
        )

        x_offset = 0.7 if row["cpu_ms_per_image"] < 24 else -0.7
        ha = "left" if row["cpu_ms_per_image"] < 24 else "right"
        y_offset = 1.6 if row["accuracy_%"] < 80 else -2.3
        label = (
            f"{row['model']}\n"
            f"{row['accuracy_%']:.2f}% | {row['total_params_M']:.2f}M params"
        )
        ax.annotate(
            label,
            xy=(row["cpu_ms_per_image"], row["accuracy_%"]),
            xytext=(row["cpu_ms_per_image"] + x_offset, row["accuracy_%"] + y_offset),
            ha=ha,
            va="center",
            fontsize=8.3,
            color="#0F172A",
            fontweight="bold" if is_selected else "normal",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.9),
        )

    for strategy, color in STRATEGY_COLORS.items():
        if strategy in df["strategy"].values:
            ax.scatter([], [], s=100, color=color, label=strategy)

    ax.set_xlim(5, df["cpu_ms_per_image"].max() + 6)
    ax.set_ylim(max(40, df["accuracy_%"].min() - 7), min(96, df["accuracy_%"].max() + 6))
    ax.set_xlabel("CPU Inference Latency (ms / image) — lower is faster", fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_ylabel("Test Accuracy (%) — higher is better", fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_title(
        "Accuracy vs. CPU Latency (Bubble Size = Total Parameters in M)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.legend(title="Training Strategy", loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_resource_cost(df: pd.DataFrame) -> plt.Figure:
    """Plot parameter footprint (total vs trainable) and training time side by side."""
    ordered = df.sort_values("total_params_M", ascending=True)
    y = np.arange(len(ordered))
    bar_h = 0.36

    fig, (ax_params, ax_time) = plt.subplots(1, 2, figsize=(10.5, max(3.8, 0.7 * len(ordered) + 1.0)), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    _style_axes(ax_params, grid_axis="x")
    bars_tot = ax_params.barh(y + bar_h / 2, ordered["total_params_M"], height=bar_h, color="#64748B", label="Total Params (M)")
    bars_trn = ax_params.barh(y - bar_h / 2, ordered["trainable_params_M"], height=bar_h, color="#0D9488", label="Trainable Params (M)")
    for bar, val in zip(bars_tot, ordered["total_params_M"]):
        ax_params.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.2f}M", va="center", fontsize=8.2, color="#1E293B")
    for bar, val in zip(bars_trn, ordered["trainable_params_M"]):
        ax_params.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.2f}M", va="center", fontsize=8.2, color="#0F766E")

    ax_params.set_yticks(y)
    ax_params.set_yticklabels(ordered["model"], fontsize=9, fontweight="bold")
    ax_params.set_xlim(0, ordered["total_params_M"].max() * 1.18)
    ax_params.set_xlabel("Parameters (Millions)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_params.set_title("Model Size & Trainable Parameters", fontsize=11, fontweight="bold", color="#0F172A")
    ax_params.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.2)

    _style_axes(ax_time, grid_axis="x")
    time_colors = [STRATEGY_COLORS.get(s, "#64748B") for s in ordered["strategy"]]
    bars_time = ax_time.barh(y, ordered["train_minutes"], height=0.55, color=time_colors, alpha=0.88)
    for bar, val in zip(bars_time, ordered["train_minutes"]):
        ax_time.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f} min", va="center", fontsize=8.5, color="#1E293B")

    ax_time.set_yticks(y)
    ax_time.set_yticklabels([])
    ax_time.set_xlim(0, ordered["train_minutes"].max() * 1.18)
    ax_time.set_xlabel("Training Time (minutes)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_time.set_title("Training Duration by Model", fontsize=11, fontweight="bold", color="#0F172A")
    ax_time.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))

    fig.tight_layout()
    return fig


def render_hero_and_kpis(results_df: pd.DataFrame | None, available_models: list[str]) -> None:
    """Render top header banner and executive KPI strip derived from CSV benchmark results."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🍽️ Food-101 CNN Benchmark & Classifier</div>
            <p class="hero-subtitle">
                Interactive inference and quantitative model evaluation across <b>20 Food-101 classes</b>
                comparing AlexNet (from scratch), ResNet-50, and EfficientNet-B0 under feature extraction and fine-tuning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if results_df is None or results_df.empty:
        return

    best_acc_row = results_df.loc[results_df["accuracy_%"].idxmax()]
    best_f1_row = results_df.loc[results_df["f1_score_test%"].idxmax()]
    fastest_row = results_df.loc[results_df["cpu_ms_per_image"].idxmin()]
    smallest_row = results_df.loc[results_df["total_params_M"].idxmin()]

    kpis = [
        ("Best Test Accuracy", f"{best_acc_row['accuracy_%']:.2f}%", best_acc_row["model"]),
        ("Best Test F1-Score", f"{best_f1_row['f1_score_test%']:.2f}%", best_f1_row["model"]),
        ("Fastest CPU Latency", f"{fastest_row['cpu_ms_per_image']:.2f} ms", fastest_row["model"]),
        ("Most Compact Model", f"{smallest_row['total_params_M']:.2f}M", f"{smallest_row['model']} ({len(available_models)} checkpoints ready)"),
    ]
    cols = st.columns(len(kpis))
    for col, (label, value, sub) in zip(cols, kpis):
        col.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.write("")


def render_sidebar(
    results_df: pd.DataFrame | None,
    available_models: list[str],
    device: str,
) -> tuple[str, int, bool]:
    """Render sidebar controls and selected model benchmark summary."""
    with st.sidebar:
        st.header("⚙️ Inference Controls")
        selected_model = st.selectbox("Active Model", available_models, index=0)
        top_k = st.slider("Top-K Predictions", min_value=3, max_value=10, value=5)
        compare_all = st.checkbox(
            "Compare all models on uploaded image",
            value=False,
            help="Run inference across every available checkpoint for side-by-side verification.",
        )

        st.divider()
        if results_df is not None and selected_model in results_df.index:
            row = results_df.loc[selected_model]
            st.subheader("📈 Selected Model Metrics")
            c1, c2 = st.columns(2)
            c1.metric("Test Accuracy", f"{row['accuracy_%']:.2f}%")
            c2.metric("Test F1-Score", f"{row['f1_score_test%']:.2f}%")

            c3, c4 = st.columns(2)
            c3.metric("Precision", f"{row['precision_test%']:.2f}%")
            c4.metric("Recall", f"{row['recall_test%']:.2f}%")

            c5, c6 = st.columns(2)
            c5.metric("Train Acc", f"{row['accuracy_train_%']:.2f}%")
            c6.metric("CPU Latency", f"{row['cpu_ms_per_image']:.2f} ms")

            st.caption(
                f"Device: `{device}` · Total Params: **{row['total_params_M']:.2f}M** "
                f"(Trainable: **{row['trainable_params_M']:.2f}M**) · "
                f"Train Time: **{row['train_minutes']:.2f} min**"
            )
        else:
            st.caption(f"Running inference on `{device}`")

        st.divider()
        with st.expander(f"Supported Food Classes ({len(CLASSES)})"):
            pills_html = "".join(
                f'<span class="class-pill">{format_class_name(c)}</span>'
                for c in CLASSES
            )
            st.markdown(f'<div class="pill-grid">{pills_html}</div>', unsafe_allow_html=True)

    return selected_model, top_k, compare_all


def render_classifier_tab(
    selected_model: str,
    top_k: int,
    compare_all: bool,
    available_models: list[str],
    results_df: pd.DataFrame | None,
    device: str,
) -> None:
    """Render the image upload and live classification tab."""
    uploaded_file = st.file_uploader(
        "Upload a food image to classify",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP",
    )

    if uploaded_file is None:
        st.info(
            "Upload a food photo above to run live classification with "
            f"**{selected_model}**."
        )
        pills_html = "".join(
            f'<span class="class-pill">{format_class_name(c)}</span>'
            for c in CLASSES
        )
        st.markdown("**Recognized Categories (20 Food-101 Classes)**")
        st.markdown(f'<div class="pill-grid">{pills_html}</div>', unsafe_allow_html=True)
        return

    image = Image.open(uploaded_file)
    with st.spinner(f"Running inference with {selected_model}..."):
        model = load_model(selected_model, device)
        predictions, infer_ms = predict_image(model, image, device, top_k=top_k)

    top_label, top_prob = predictions[0]

    col_img, col_res = st.columns([1, 1.25], gap="large")
    with col_img:
        st.image(image, caption=f"{uploaded_file.name} ({image.width}×{image.height} px)", use_container_width=True)
        st.caption(
            f"Model: `{selected_model}` · Device: `{device.upper()}` · "
            f"Inference latency: **{infer_ms:.1f} ms**"
        )

    with col_res:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Top-1 Prediction</div>
                <div class="pred-class">{format_class_name(top_label)}</div>
                <div>Confidence: <b>{top_prob * 100:.2f}%</b> · Class ID: <code>{top_label}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_pred = plot_top_k_predictions(predictions)
        st.pyplot(fig_pred, use_container_width=True)
        plt.close(fig_pred)

        pred_df = pd.DataFrame(
            {
                "Rank": list(range(1, len(predictions) + 1)),
                "Food Class": [format_class_name(label) for label, _ in predictions],
                "Class ID": [label for label, _ in predictions],
                "Confidence (%)": [round(prob * 100, 2) for _, prob in predictions],
            }
        )
        st.dataframe(
            pred_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Rank": st.column_config.NumberColumn(width="small"),
                "Confidence (%)": st.column_config.ProgressColumn(
                    "Confidence (%)",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
            },
        )

    if compare_all and len(available_models) > 1:
        st.divider()
        st.subheader("🔄 Multi-Model Prediction Comparison")
        comparison_rows = []
        with st.spinner("Evaluating image across all available checkpoints..."):
            for model_name in available_models:
                m = load_model(model_name, device)
                preds, ms = predict_image(m, image, device, top_k=1)
                lbl, prb = preds[0]
                test_acc = (
                    float(results_df.loc[model_name, "accuracy_%"])
                    if results_df is not None and model_name in results_df.index
                    else None
                )
                comparison_rows.append(
                    {
                        "Model": model_name,
                        "Predicted Class": format_class_name(lbl),
                        "Confidence (%)": round(prb * 100, 2),
                        "Live Latency (ms)": round(ms, 1),
                        "Benchmark Test Acc (%)": test_acc,
                    }
                )
        comp_df = pd.DataFrame(comparison_rows).sort_values("Confidence (%)", ascending=False)
        st.dataframe(
            comp_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Confidence (%)": st.column_config.ProgressColumn(
                    "Confidence (%)", format="%.2f%%", min_value=0.0, max_value=100.0
                ),
                "Benchmark Test Acc (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )


def render_plots_tab(results_df: pd.DataFrame | None, selected_model: str) -> None:
    """Render benchmark plots powered by tp6_food101_results.csv."""
    if results_df is None or results_df.empty:
        st.warning(f"Benchmark file not found or empty: `{RESULTS_CSV}`")
        return

    st.subheader("📊 Quantitative Benchmark Analysis")
    st.markdown(
        '<div class="section-caption">Visualizations generated directly from '
        '<code>tp6_food101_results.csv</code> across all evaluated architectures and training regimes.</div>',
        unsafe_allow_html=True,
    )

    fcol1, fcol2 = st.columns([1.1, 1.9])
    with fcol1:
        strategies = ["All"] + sorted(results_df["strategy"].unique().tolist())
        chosen_strategy = st.selectbox("Filter by Training Strategy", strategies, index=0)
    with fcol2:
        chosen_metrics = st.multiselect(
            "Metrics for Performance Chart",
            options=list(METRIC_PALETTE.keys()),
            default=["accuracy_train_%", "accuracy_%", "precision_test%", "recall_test%", "f1_score_test%"],
            format_func=lambda key: METRIC_PALETTE[key][0],
        )

    plot_df = (
        results_df
        if chosen_strategy == "All"
        else results_df[results_df["strategy"] == chosen_strategy]
    )

    if plot_df.empty:
        st.info("No models match the selected filter.")
        return

    if chosen_metrics:
        fig_perf = plot_performance_comparison(plot_df, chosen_metrics, highlight_model=selected_model)
        st.pyplot(fig_perf, use_container_width=True)
        plt.close(fig_perf)
    else:
        st.info("Select at least one metric above to render the comparison bar chart.")

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        fig_tradeoff = plot_efficiency_tradeoff(plot_df, highlight_model=selected_model)
        st.pyplot(fig_tradeoff, use_container_width=True)
        plt.close(fig_tradeoff)

    with col_right:
        fig_gap = plot_generalization_gap(plot_df)
        st.pyplot(fig_gap, use_container_width=True)
        plt.close(fig_gap)

    fig_cost = plot_resource_cost(plot_df)
    st.pyplot(fig_cost, use_container_width=True)
    plt.close(fig_cost)

    best_row = results_df.loc[results_df["accuracy_%"].idxmax()]
    eff_row = results_df.loc[results_df["cpu_ms_per_image"].idxmin()]
    ft_eff = results_df.loc["EfficientNet-B0 (fine-tuning)"] if "EfficientNet-B0 (fine-tuning)" in results_df.index else None

    with st.expander("💡 Key Benchmark Takeaways", expanded=True):
        bullets = [
            f"- **Highest Accuracy & F1:** `{best_row['model']}` leads with **{best_row['accuracy_%']:.2f}%** test accuracy and **{best_row['f1_score_test%']:.2f}%** F1-score.",
            f"- **Fastest CPU Inference:** `{eff_row['model']}` runs at **{eff_row['cpu_ms_per_image']:.2f} ms/img** with only **{eff_row['total_params_M']:.2f}M** parameters.",
        ]
        if ft_eff is not None:
            bullets.append(
                f"- **Best Accuracy-to-Size Ratio:** `EfficientNet-B0 (fine-tuning)` reaches **{ft_eff['accuracy_%']:.2f}%** accuracy "
                f"(within **{best_row['accuracy_%'] - ft_eff['accuracy_%']:.2f} pp** of ResNet-50 fine-tuning) while using "
                f"**{best_row['total_params_M'] / ft_eff['total_params_M']:.1f}× fewer parameters** and running ~**{best_row['cpu_ms_per_image'] / ft_eff['cpu_ms_per_image']:.1f}× faster** on CPU."
            )
        st.markdown("\n".join(bullets))


def render_table_tab(results_df: pd.DataFrame | None) -> None:
    """Render formatted, sortable, and downloadable benchmark table from tp6_food101_results.csv."""
    if results_df is None or results_df.empty:
        st.warning(f"Benchmark file not found or empty: `{RESULTS_CSV}`")
        return

    st.subheader("📋 Benchmark Results Table")
    st.markdown(
        '<div class="section-caption">Complete evaluation metrics loaded from '
        '<code>tp6_food101_results.csv</code>. Sort, inspect raw values, or export CSV.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    sort_options = {
        "Test Accuracy (%)": "accuracy_%",
        "Test F1-Score (%)": "f1_score_test%",
        "Test Precision (%)": "precision_test%",
        "Test Recall (%)": "recall_test%",
        "Train Accuracy (%)": "accuracy_train_%",
        "Generalization Gap (pp)": "overfit_gap_%",
        "Total Params (M)": "total_params_M",
        "Trainable Params (M)": "trainable_params_M",
        "Training Time (min)": "train_minutes",
        "CPU Latency (ms/img)": "cpu_ms_per_image",
    }
    with c1:
        sort_label = st.selectbox("Sort Table By", list(sort_options.keys()), index=0)
    with c2:
        sort_desc = st.radio("Order", ["Descending", "Ascending"], horizontal=True, index=0) == "Descending"
    with c3:
        show_raw = st.toggle("Show Raw CSV Columns", value=False)

    sorted_df = results_df.sort_values(sort_options[sort_label], ascending=not sort_desc).reset_index(drop=True)

    if show_raw:
        raw_cols = [
            "model",
            "accuracy_train_%",
            "accuracy_%",
            "precision_test%",
            "recall_test%",
            "f1_score_test%",
            "total_params_M",
            "trainable_params_M",
            "train_minutes",
            "cpu_ms_per_image",
        ]
        display_df = sorted_df[raw_cols]
        st.dataframe(display_df, hide_index=True, use_container_width=True)
    else:
        display_df = sorted_df[
            [
                "model",
                "architecture",
                "strategy",
                "accuracy_train_%",
                "accuracy_%",
                "overfit_gap_%",
                "precision_test%",
                "recall_test%",
                "f1_score_test%",
                "total_params_M",
                "trainable_params_M",
                "train_minutes",
                "cpu_ms_per_image",
            ]
        ].rename(
            columns={
                "model": "Model",
                "architecture": "Architecture",
                "strategy": "Strategy",
                "accuracy_train_%": "Train Acc (%)",
                "accuracy_%": "Test Acc (%)",
                "overfit_gap_%": "Train-Test Gap (pp)",
                "precision_test%": "Precision (%)",
                "recall_test%": "Recall (%)",
                "f1_score_test%": "F1-Score (%)",
                "total_params_M": "Total Params (M)",
                "trainable_params_M": "Trainable Params (M)",
                "train_minutes": "Train Time (min)",
                "cpu_ms_per_image": "CPU Latency (ms/img)",
            }
        )
        st.dataframe(
            display_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Train Acc (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Test Acc (%)": st.column_config.ProgressColumn(
                    "Test Acc (%)", format="%.2f%%", min_value=0.0, max_value=100.0
                ),
                "Train-Test Gap (pp)": st.column_config.NumberColumn(format="%+.2f"),
                "Precision (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Recall (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "F1-Score (%)": st.column_config.ProgressColumn(
                    "F1-Score (%)", format="%.2f%%", min_value=0.0, max_value=100.0
                ),
                "Total Params (M)": st.column_config.NumberColumn(format="%.2fM"),
                "Trainable Params (M)": st.column_config.NumberColumn(format="%.2fM"),
                "Train Time (min)": st.column_config.NumberColumn(format="%.2f min"),
                "CPU Latency (ms/img)": st.column_config.NumberColumn(format="%.2f ms"),
            },
        )

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Table as CSV",
        data=csv_bytes,
        file_name="tp6_food101_benchmark_summary.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="Food-101 Benchmark & Image Classifier",
        page_icon="🍽️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_styles()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    available_models = [
        name
        for name, spec in MODEL_SPECS.items()
        if (APP_DIR / spec["checkpoint"]).exists()
    ]
    if not available_models:
        st.error("No trained `.pt` model checkpoints were found in this directory.")
        st.stop()

    results_df = load_benchmark_results()
    render_hero_and_kpis(results_df, available_models)
    selected_model, top_k, compare_all = render_sidebar(results_df, available_models, device)

    tab_classify, tab_plots, tab_table = st.tabs(
        ["🖼️ Image Classifier", "📊 Benchmark Plots", "📋 Benchmark Table"]
    )
    with tab_classify:
        render_classifier_tab(
            selected_model=selected_model,
            top_k=top_k,
            compare_all=compare_all,
            available_models=available_models,
            results_df=results_df,
            device=device,
        )
    with tab_plots:
        render_plots_tab(results_df, selected_model=selected_model)
    with tab_table:
        render_table_tab(results_df)


if __name__ == "__main__":
    main()
