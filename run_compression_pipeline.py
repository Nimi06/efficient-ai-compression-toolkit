import copy
import torch
import torchvision.models as models

from src.benchmark import benchmark_model
from src.quantization import apply_dynamic_quantization
from src.pruning import apply_structured_pruning
from src.utils import compression_ratio


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    baseline_model = models.resnet18(weights=None)

    print("Benchmarking baseline model...")
    baseline_metrics = benchmark_model(baseline_model, device=device)
    print(baseline_metrics)

    print("Applying structured pruning...")
    pruned_model = apply_structured_pruning(copy.deepcopy(baseline_model), amount=0.30)
    pruned_metrics = benchmark_model(pruned_model, device=device)
    print(pruned_metrics)

    print("Applying dynamic PTQ...")
    quantized_model = apply_dynamic_quantization(copy.deepcopy(baseline_model).cpu())
    quantized_metrics = benchmark_model(quantized_model, device="cpu")
    print(quantized_metrics)

    print("Compression Summary")
    print({
        "baseline_size_mb": baseline_metrics["model_size_mb"],
        "pruned_size_mb": pruned_metrics["model_size_mb"],
        "quantized_size_mb": quantized_metrics["model_size_mb"],
        "pruned_compression_ratio": round(compression_ratio(baseline_metrics["model_size_mb"], pruned_metrics["model_size_mb"]), 2),
        "quantized_compression_ratio": round(compression_ratio(baseline_metrics["model_size_mb"], quantized_metrics["model_size_mb"]), 2),
    })


if __name__ == "__main__":
    main()
