import os
import torch


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: torch.nn.Module, path: str = "temp_model.pt") -> float:
    torch.save(model.state_dict(), path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    os.remove(path)
    return size_mb


def compression_ratio(original_size: float, compressed_size: float) -> float:
    if compressed_size == 0:
        return 0.0
    return original_size / compressed_size
