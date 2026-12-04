import torch


def portable_weights(value):
    """Keep checkpoints readable by PyTorch's safe loader on every backend."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: portable_weights(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_weights(item) for item in value]
    if isinstance(value, tuple):
        return tuple(portable_weights(item) for item in value)
    return value
