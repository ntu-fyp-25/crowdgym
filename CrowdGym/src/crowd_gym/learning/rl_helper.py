import os
import re
from matplotlib import pyplot as plt
import numpy as np
from tensordict import TensorDict
import torch
import torch.nn as nn

from torchrl.objectives.value import GAE
from torchrl.objectives import PPOLoss
from torchrl.data import ReplayBuffer
from torchrl.modules import ProbabilisticActor


def save_checkpoint_ppo(
    epoch, 
    model, critic, 
    optimizer_model, optimizer_critic, 
    info: dict,
    checkpoint_dir="model_checkpoints",
    savename_prefix="checkpoint_ep"
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "optimizer_model_state_dict": optimizer_model.state_dict(),
        "optimizer_critic_state_dict": optimizer_critic.state_dict(),
    }

    for key, value in info.items():
        if isinstance(value, (int, float)):
            checkpoint[key] = value

    path = f"{checkpoint_dir}/{savename_prefix}{epoch}.pth"
    torch.save(checkpoint, path)


def save_checkpoint_ac2(
    epoch,
    model,
    critic,
    optimizer,
    info: dict,
    checkpoint_dir="model_checkpoints",
    savename_prefix="checkpoint_ep",
):
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    # Save scalar info (losses, entropy, etc.)
    for key, value in info.items():
        if isinstance(value, (int, float)):
            checkpoint[key] = value

    path = f"{checkpoint_dir}/{savename_prefix}{epoch}.pth"
    torch.save(checkpoint, path)

    print(f"Saved checkpoint to {path}")


def load_latest_checkpoint_ppo(
    model, 
    critic, 
    optimizer_model, 
    optimizer_critic, 
    device='cpu',
    checkpoint_dir="model_checkpoints",
    savename_prefix="checkpoint_ep"
):
    files = [f for f in os.listdir(checkpoint_dir) if f.startswith(savename_prefix)]

    if not files:
        print("No checkpoint found, starting from scratch.")
        return 0

    # find latest epoch
    epochs = [(int(re.search(r"ep(\d+)", f).group(1)), f) for f in files]
    latest_epoch, latest_file = max(epochs, key=lambda x: x[0])

    checkpoint = torch.load(
        os.path.join(checkpoint_dir, latest_file),
        map_location=device
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    critic.load_state_dict(checkpoint["critic_state_dict"])
    optimizer_model.load_state_dict(checkpoint["optimizer_model_state_dict"])
    optimizer_critic.load_state_dict(checkpoint["optimizer_critic_state_dict"])

    print(f"Loaded checkpoint from epoch {latest_epoch}")
    return latest_epoch + 1


def load_latest_checkpoint_a2c(
    model,
    critic,
    optimizer,
    device="cpu",
    checkpoint_dir="model_checkpoints",
    savename_prefix="checkpoint_ep",
):
    files = [
        f for f in os.listdir(checkpoint_dir)
        if f.startswith(savename_prefix)
    ]

    if not files:
        print("No checkpoint found, starting from scratch.")
        return 0

    # Find latest epoch
    epochs = [
        (int(re.search(r"ep(\d+)", f).group(1)), f)
        for f in files
    ]
    latest_epoch, latest_file = max(epochs, key=lambda x: x[0])

    checkpoint = torch.load(
        os.path.join(checkpoint_dir, latest_file),
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    critic.load_state_dict(checkpoint["critic_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    print(f"Loaded checkpoint from epoch {latest_epoch}")
    return latest_epoch + 1


def get_checkpoint_infos(
    checkpoint_dir="model_checkpoints",
    savename_prefix="checkpoint_ep"
):
    files = [
        f for f in os.listdir(checkpoint_dir)
        if f.startswith(savename_prefix)
    ]

    checkpoints_meta = []

    for fname in sorted(files):
        path = os.path.join(checkpoint_dir, fname)
        checkpoint: dict = torch.load(path, map_location=torch.device('cpu'))

        meta = dict()

        for key, value in checkpoint.items():
            if isinstance(value, (int, float)):
                meta[key] = value

        checkpoints_meta.append(meta)

    return checkpoints_meta


def plot_training_metrics(history):
    # sort by epoch
    history: list[dict] = sorted(history, key=lambda x: x["epoch"])

    epochs = [h["epoch"] for h in history]

    # infer metric keys (everything except 'epoch')
    metric_keys = [k for k in history[-1].keys() if k != "epoch"]

    n_metrics = len(metric_keys)
    fig, axes = plt.subplots(
        n_metrics, 1,
        figsize=(10, 3 * n_metrics),
        sharex=True
    )

    # ensure axes is iterable for single-metric case
    if n_metrics == 1:
        axes = [axes]

    for ax, key in zip(axes, metric_keys):
        values = [h.get(key, np.nan) for h in history]
        ax.plot(epochs, values, marker="o")
        ax.set_ylabel(key.replace("_", " ").title())
        ax.grid(True)

    axes[-1].set_xlabel("Epoch")
    plt.tight_layout()
    plt.show()


def reset_policy_head(actor: ProbabilisticActor):
    for m in actor.policy_head.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=0.01)
            nn.init.zeros_(m.bias)
