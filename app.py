"""Streamlit web app for classifying Food-101 images (20-class subset)."""

from pathlib import Path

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

TEST_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def format_class_name(label: str) -> str:
    """Convert snake_case Food-101 label into a readable title."""
    return label.replace("_", " ").title()


@st.cache_data
def load_benchmark_results() -> pd.DataFrame | None:
    """Load saved evaluation metrics if available."""
    if not RESULTS_CSV.exists():
        return None
    return pd.read_csv(RESULTS_CSV).set_index("model")


@st.cache_resource
def load_model(model_name: str, device: str) -> nn.Module:
    """Instantiate architecture, load trained weights, and prepare for eval."""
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
) -> list[tuple[str, float]]:
    """Run preprocessing and return top-k (class_name, probability) predictions."""
    rgb_image = image.convert("RGB")
    tensor = TEST_TRANSFORM(rgb_image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(CLASSES)))
    return [
        (CLASSES[idx.item()], prob.item())
        for idx, prob in zip(top_indices, top_probs)
    ]


def main() -> None:
    st.set_page_config(
        page_title="Food-101 Image Classifier",
        page_icon="🍽️",
        layout="centered",
    )

    st.title("🍽️ Food-101 Image Classifier")
    st.write(
        "Upload a food photo to classify it into one of the **20 Food-101 classes** "
        "using the models trained in `TP6_Food101.ipynb`."
    )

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

    with st.sidebar:
        st.header("Model Settings")
        selected_model = st.selectbox("Choose model", available_models, index=0)
        top_k = st.slider("Top predictions to show", min_value=3, max_value=10, value=5)

        if results_df is not None and selected_model in results_df.index:
            row = results_df.loc[selected_model]
            st.subheader("Benchmark Metrics")
            col1, col2 = st.columns(2)
            col1.metric("Test Accuracy", f"{row['accuracy_%']:.2f}%")
            col2.metric("Macro F1", f"{row['macro_F1_%']:.2f}%")
            st.caption(
                f"Device: `{device}` | Params: {row['total_params_M']:.2f}M | "
                f"CPU latency: {row['cpu_ms_per_image']:.1f} ms/img"
            )
        else:
            st.caption(f"Running inference on `{device}`")

        with st.expander("Supported 20 Food Classes"):
            st.markdown("\n".join(f"- {format_class_name(c)} (`{c}`)" for c in CLASSES))

    uploaded_file = st.file_uploader(
        "Choose a food image...",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        st.info("Upload an image file above to run classification.")
        return

    image = Image.open(uploaded_file)

    with st.spinner(f"Loading {selected_model} and classifying image..."):
        model = load_model(selected_model, device)
        predictions = predict_image(model, image, device, top_k=top_k)

    top_label, top_prob = predictions[0]

    col_img, col_res = st.columns([1, 1])
    with col_img:
        st.image(image, caption="Uploaded Image", width="stretch")

    with col_res:
        st.subheader("Prediction")
        st.metric(
            label="Predicted Class",
            value=format_class_name(top_label),
            delta=f"{top_prob * 100:.2f}% confidence",
        )
        st.caption(f"Class ID: `{top_label}`")

        st.subheader(f"Top-{len(predictions)} Probabilities")
        chart_df = pd.DataFrame(
            {
                "Class": [format_class_name(label) for label, _ in predictions],
                "Confidence (%)": [round(prob * 100, 2) for _, prob in predictions],
            }
        )
        st.bar_chart(chart_df.set_index("Class"))
        st.dataframe(chart_df, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
