"""Training loop for generative baseball model."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import GameSequenceDataset, collate_games
from .model import BaseballMLP, ModelConfig


@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    max_epochs: int = 30
    patience: int = 5
    grad_clip: float = 1.0
    seed: int = 42
    val_frac: float = 0.10  # last 10% of games for validation
    device: str = "mps"


def get_device(config: TrainConfig) -> torch.device:
    if config.device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if config.device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_epoch(
    model: BaseballMLP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    device: torch.device,
    grad_clip: float,
    class_weights: torch.Tensor | None = None,
) -> dict:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch in loader:
        states = batch["states"].to(device)
        bat = batch["batter_stats"].to(device)
        pit = batch["pitcher_stats"].to(device)
        targets = batch["outcomes"].to(device)
        mask = batch["mask"].to(device)

        logits = model(states, bat, pit)  # [B, T, C]

        # Flatten and mask
        logits_flat = logits[mask]      # [N, C]
        targets_flat = targets[mask]    # [N]

        loss = F.cross_entropy(logits_flat, targets_flat, weight=class_weights)

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * targets_flat.size(0)
        preds = logits_flat.argmax(dim=-1)
        total_correct += (preds == targets_flat).sum().item()
        total_count += targets_flat.size(0)

    return {
        "loss": total_loss / total_count,
        "accuracy": total_correct / total_count,
        "n_samples": total_count,
    }


@torch.no_grad()
def validate(
    model: BaseballMLP,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch in loader:
        states = batch["states"].to(device)
        bat = batch["batter_stats"].to(device)
        pit = batch["pitcher_stats"].to(device)
        targets = batch["outcomes"].to(device)
        mask = batch["mask"].to(device)

        logits = model(states, bat, pit)
        logits_flat = logits[mask]
        targets_flat = targets[mask]

        loss = F.cross_entropy(logits_flat, targets_flat)

        total_loss += loss.item() * targets_flat.size(0)
        preds = logits_flat.argmax(dim=-1)
        total_correct += (preds == targets_flat).sum().item()
        total_count += targets_flat.size(0)

    return {
        "loss": total_loss / total_count,
        "accuracy": total_correct / total_count,
        "n_samples": total_count,
    }


def train_model(
    dataset: GameSequenceDataset,
    model_config: ModelConfig | None = None,
    train_config: TrainConfig | None = None,
    save_dir: Path | None = None,
) -> tuple[BaseballMLP, dict]:
    """Train the model on a dataset, return trained model and metrics."""
    if model_config is None:
        model_config = ModelConfig()
    if train_config is None:
        train_config = TrainConfig()

    torch.manual_seed(train_config.seed)
    np.random.seed(train_config.seed)

    device = get_device(train_config)
    print(f"  Device: {device}")

    # Train/val split (temporal: last val_frac games)
    n = len(dataset)
    n_val = max(1, int(n * train_config.val_frac))
    n_train = n - n_val
    train_ds = Subset(dataset, list(range(n_train)))
    val_ds = Subset(dataset, list(range(n_train, n)))

    train_loader = DataLoader(
        train_ds,
        batch_size=train_config.batch_size,
        shuffle=True,
        collate_fn=collate_games,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_config.batch_size,
        shuffle=False,
        collate_fn=collate_games,
        num_workers=0,
    )

    # Compute class weights from training data (inverse frequency, sqrt-smoothed)
    all_outcomes = []
    for i in range(n_train):
        sample = dataset[i]
        all_outcomes.append(sample["outcomes"])
    all_outcomes = torch.cat(all_outcomes)
    class_counts = torch.bincount(all_outcomes, minlength=model_config.n_outcomes).float()
    class_counts = class_counts.clamp(min=1)
    # sqrt(median/freq) weighting — upweights rare classes mildly, capped at 5x
    median_count = class_counts.median()
    class_weights = (median_count / class_counts).sqrt().clamp(max=5.0).to(device)
    print(f"  Class weights: {class_weights.cpu().numpy().round(2)}")

    # Provide actual class frequencies to the model for bias initialization
    class_freqs = (class_counts / class_counts.sum()).numpy()
    model_config.class_freqs = class_freqs

    model = BaseballMLP(model_config).to(device)
    print(f"  Parameters: {model.param_count():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.lr,
        weight_decay=train_config.weight_decay,
    )

    # Linear warmup then constant
    total_steps = len(train_loader) * train_config.max_epochs
    warmup = train_config.warmup_steps

    def lr_lambda(step):
        if step < warmup:
            return step / max(warmup, 1)
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = []

    for epoch in range(1, train_config.max_epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, train_config.grad_clip,
            class_weights=class_weights,
        )
        val_metrics = validate(model, val_loader, device)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "elapsed": elapsed,
        })

        improved = val_metrics["loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        marker = " *" if improved else ""
        print(
            f"  Epoch {epoch:2d}: "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.3f} | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.3f} "
            f"({elapsed:.1f}s){marker}"
        )

        if patience_counter >= train_config.patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Save model
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state or model.state_dict(), save_dir / "model.pt")
        meta = {
            "model_config": {
                "d_player": model_config.d_player,
                "hidden_dim": model_config.hidden_dim,
                "n_hidden": model_config.n_hidden,
                "dropout": model_config.dropout,
                "n_outcomes": model_config.n_outcomes,
            },
            "train_config": {
                "lr": train_config.lr,
                "batch_size": train_config.batch_size,
                "max_epochs": train_config.max_epochs,
                "seed": train_config.seed,
            },
            "best_val_loss": best_val_loss,
            "best_val_acc": history[-1]["val_acc"] if history else 0,
            "n_train": n_train,
            "n_val": n_val,
            "epochs_trained": len(history),
            "param_count": model.param_count(),
        }
        with open(save_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  Model saved to {save_dir}")

    return model, {
        "best_val_loss": best_val_loss,
        "history": history,
        "n_train": n_train,
        "n_val": n_val,
    }


def load_model(
    save_dir: Path,
    device: str = "mps",
) -> BaseballMLP:
    """Load a saved model."""
    with open(save_dir / "meta.json") as f:
        meta = json.load(f)

    mc = meta["model_config"]
    config = ModelConfig(
        d_player=mc["d_player"],
        hidden_dim=mc["hidden_dim"],
        n_hidden=mc["n_hidden"],
        dropout=mc["dropout"],
        n_outcomes=mc["n_outcomes"],
    )

    model = BaseballMLP(config)
    state_dict = torch.load(save_dir / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
