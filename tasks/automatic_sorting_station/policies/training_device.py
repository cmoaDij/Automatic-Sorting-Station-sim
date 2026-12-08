"""Select and record a PyTorch optimizer device for station training."""


def resolve_training_device(request):
    import torch

    device = torch.device(request)
    if device.type == "cpu" and device.index is None:
        return device
    if device.type != "cuda":
        raise ValueError("Select cuda, cuda:N, or cpu for the training device.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but PyTorch cannot access a CUDA device.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is not visible to PyTorch.")
    return torch.device("cuda", index)


def training_device_details(device):
    import torch

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    return {"training_device": str(device), "training_device_name": name}
