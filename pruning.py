import torch
import torch.nn.utils.prune as prune


def apply_structured_pruning(model: torch.nn.Module, amount: float = 0.30):
    """
    Applies structured channel pruning to Conv2d layers.
    This is useful for reducing compute in CNN-style perception models.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.ln_structured(module, name="weight", amount=amount, n=2, dim=0)
            prune.remove(module, "weight")
    return model


def apply_unstructured_pruning(model: torch.nn.Module, amount: float = 0.30):
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return model
