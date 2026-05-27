import time
import torch
from .utils import get_model_size_mb, count_parameters


def benchmark_model(model, input_shape=(1, 3, 224, 224), warmup=20, iterations=100, device="cpu"):
    model.eval().to(device)
    dummy_input = torch.randn(*input_shape).to(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)
    end = time.perf_counter()

    avg_latency_ms = ((end - start) / iterations) * 1000
    throughput = 1000 / avg_latency_ms if avg_latency_ms > 0 else 0

    return {
        "avg_latency_ms": round(avg_latency_ms, 3),
        "throughput_fps": round(throughput, 3),
        "model_size_mb": round(get_model_size_mb(model), 3),
        "trainable_parameters": count_parameters(model),
        "device": device,
    }
