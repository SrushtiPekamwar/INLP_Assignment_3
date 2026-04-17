import os
from pathlib import Path

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        },
        path,
    )
    
    return path


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No checkpoint found at {path}")
        
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    
    # Handle both full checkpoint dicts and raw state dicts
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return {"epoch": checkpoint.get("epoch", 0), "loss": checkpoint.get("loss", 0.0)}
    else:
        # Assume it's a raw state dict
        model.load_state_dict(checkpoint)
        return {"epoch": 0, "loss": 0.0}

def load_checkpoint_flexible(
    model: torch.nn.Module,
    checkpoint_path: str | None = None,
    hf_repo_id: str | None = None,
    device: str = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """
    Loads a checkpoint from a local path or downloads it from Hugging Face Hub if not found.
    """
    import os
    from src.utils.hf_wandb import pull_from_hub
    
    if checkpoint_path and os.path.isfile(checkpoint_path):
        print(f"Loading local checkpoint from {checkpoint_path}")
        return load_checkpoint(checkpoint_path, model, optimizer, device)
    
    if hf_repo_id:
        print(f"Local checkpoint not found. Attempting to download from HF: {hf_repo_id}")
        # Determine filename to look for on HF
        filename = os.path.basename(checkpoint_path) if checkpoint_path else "best_model.pt"
        
        try:
            remote_path = pull_from_hub(hf_repo_id, filename)
            return load_checkpoint(remote_path, model, optimizer, device)
        except Exception as e:
            print(f"Failed to load '{filename}' from HF: {e}. Trying fallback 'best_checkpoint.pt'...")
            try:
                remote_path = pull_from_hub(hf_repo_id, "best_checkpoint.pt")
                return load_checkpoint(remote_path, model, optimizer, device)
            except Exception as e2:
                print(f"Failed to load fallback from HF: {e2}")
    
    error_msg = f"Checkpoint not found locally at {checkpoint_path}"
    if hf_repo_id:
        error_msg += f" and failed to download from HF: {hf_repo_id}"
    raise FileNotFoundError(error_msg)
