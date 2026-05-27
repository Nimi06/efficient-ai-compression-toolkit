import torch


def apply_dynamic_quantization(model: torch.nn.Module):
    """
    Applies PyTorch dynamic post-training quantization.
    Best suited for Linear/LSTM-heavy models and useful as a simple PTQ reference.
    """
    model.eval()
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    return quantized_model


def describe_quantization_strategy():
    return {
        "ptq": "Post-training quantization after model training using representative calibration data.",
        "qat": "Quantization-aware training simulates quantization noise during training for better accuracy retention.",
        "mixed_precision": "Keep sensitive layers in FP16/FP32 while quantizing compute-heavy layers to INT8.",
    }
