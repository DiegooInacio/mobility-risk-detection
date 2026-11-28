"""Adaptador do modelo, carregado apenas quando necessário."""

import numpy as np

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
METRIC_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


def estimate(image, device="auto", model_id=MODEL_ID):
    predict, selected = load_estimator(device, model_id)
    return predict(image), selected


def load_estimator(device="auto", model_id=MODEL_ID):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    selected = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    processor = AutoImageProcessor.from_pretrained(model_id, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(selected).eval()
    def predict(image):
        inputs = processor(images=image, return_tensors="pt").to(selected)
        with torch.inference_mode():
            prediction = model(**inputs).predicted_depth
            resized = torch.nn.functional.interpolate(
                prediction.unsqueeze(1), size=(image.height, image.width),
                mode="bicubic", align_corners=False,
            )
        return resized[0, 0].cpu().numpy().astype(np.float32)

    return predict, selected
