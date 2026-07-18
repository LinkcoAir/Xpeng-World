#!/usr/bin/env python3
"""
xpworld_world_model/train.py
Training script for the TrajectoryTransformer world model.

Usage:
    python train.py --data_path ./data/trajectories.npz --epochs 100

Data format (.npz):
    observations: (N, obs_len, 3)  # [x, y, heading]
    targets:      (N, pred_len, 2) # [x, y]
"""

import argparse
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# Allow running as standalone script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xpworld_world_model.model import (
    TrajectoryTransformer,
    TrajectoryLoss,
    create_model,
)


def generate_synthetic_data(num_samples=10000, obs_len=50, pred_len=30):
    """Generate synthetic trajectory data for training/testing."""
    np.random.seed(42)

    observations = []
    targets = []

    for _ in range(num_samples):
        # Random initial position
        x0 = np.random.uniform(-10, 10)
        y0 = np.random.uniform(-10, 10)
        heading = np.random.uniform(0, 2 * np.pi)
        speed = np.random.uniform(0.5, 5.0)  # m/s

        # Generate full trajectory
        total_len = obs_len + pred_len
        dt = 0.1  # 100ms per step

        traj_x = [x0]
        traj_y = [y0]
        headings = [heading]

        for t in range(1, total_len):
            # Add some randomness to heading
            heading += np.random.normal(0, 0.05)
            curr_speed = speed + np.random.normal(0, 0.2)

            traj_x.append(traj_x[-1] + curr_speed * np.cos(heading) * dt)
            traj_y.append(traj_y[-1] + curr_speed * np.sin(heading) * dt)
            headings.append(heading)

        # Stack into (obs_len, 3) and (pred_len, 2)
        obs = np.stack([
            np.array(traj_x[:obs_len]),
            np.array(traj_y[:obs_len]),
            np.array(headings[:obs_len]),
        ], axis=1).astype(np.float32)

        tgt = np.stack([
            np.array(traj_x[obs_len:]),
            np.array(traj_y[obs_len:]),
        ], axis=1).astype(np.float32)

        observations.append(obs)
        targets.append(tgt)

    return (
        np.stack(observations),  # (N, obs_len, 3)
        np.stack(targets),       # (N, pred_len, 2)
    )


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_pos = 0.0
    total_smooth = 0.0
    total_conf = 0.0
    n_batches = len(dataloader)

    for batch_idx, (obs, tgt) in enumerate(dataloader):
        obs = obs.to(device)
        tgt = tgt.to(device)

        optimizer.zero_grad()
        pred, confidence = model(obs)
        loss, losses = criterion(pred, tgt, confidence)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        total_pos += losses['pos_loss']
        total_smooth += losses['smooth_loss']
        total_conf += losses['conf_loss']

        if batch_idx % 50 == 0:
            print(
                f'  Batch {batch_idx}/{n_batches}: '
                f'loss={loss.item():.4f}, pos={losses["pos_loss"]:.4f}, '
                f'smooth={losses["smooth_loss"]:.4f}, conf={losses["conf_loss"]:.4f}'
            )

    return {
        'loss': total_loss / n_batches,
        'pos_loss': total_pos / n_batches,
        'smooth_loss': total_smooth / n_batches,
        'conf_loss': total_conf / n_batches,
    }


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    total_ade = 0.0   # Average Displacement Error
    total_fde = 0.0   # Final Displacement Error

    with torch.no_grad():
        for obs, tgt in dataloader:
            obs = obs.to(device)
            tgt = tgt.to(device)

            pred, confidence = model(obs)
            loss, _ = criterion(pred, tgt, confidence)
            total_loss += loss.item()

            # ADE: average L2 distance over all predicted timesteps
            ade = torch.mean(torch.norm(pred - tgt, dim=-1))
            total_ade += ade.item()

            # FDE: L2 distance at final timestep
            fde = torch.mean(torch.norm(pred[:, -1] - tgt[:, -1], dim=-1))
            total_fde += fde.item()

    n = len(dataloader)
    return {
        'loss': total_loss / n,
        'ade': total_ade / n,
        'fde': total_fde / n,
    }


def main():
    parser = argparse.ArgumentParser(description='Train XP World Model')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to .npz file with observations/targets')
    parser.add_argument('--output_dir', type=str, default='./models',
                        help='Directory to save trained model')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--obs_len', type=int, default=50,
                        help='Observation length (past frames)')
    parser.add_argument('--pred_len', type=int, default=30,
                        help='Prediction length (future frames)')
    parser.add_argument('--d_model', type=int, default=128,
                        help='Transformer hidden dimension')
    parser.add_argument('--synthetic_samples', type=int, default=10000,
                        help='Number of synthetic samples if no data_path')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device: cuda or cpu')

    args = parser.parse_args()

    # ---- Device ----
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # ---- Load or generate data ----
    if args.data_path and os.path.exists(args.data_path):
        print(f'Loading data from {args.data_path}')
        data = np.load(args.data_path)
        observations = data['observations']
        targets = data['targets']
    else:
        print(f'Generating {args.synthetic_samples} synthetic trajectories')
        observations, targets = generate_synthetic_data(
            num_samples=args.synthetic_samples,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
        )

    # Normalize
    obs_mean = observations.mean(axis=(0, 1), keepdims=True)
    obs_std = observations.std(axis=(0, 1), keepdims=True) + 1e-8
    observations = (observations - obs_mean) / obs_std

    tgt_mean = targets.mean(axis=(0, 1), keepdims=True)
    tgt_std = targets.std(axis=(0, 1), keepdims=True) + 1e-8
    targets = (targets - tgt_mean) / tgt_std

    # Save normalization stats
    os.makedirs(args.output_dir, exist_ok=True)
    np.savez(
        os.path.join(args.output_dir, 'norm_stats.npz'),
        obs_mean=obs_mean, obs_std=obs_std,
        tgt_mean=tgt_mean, tgt_std=tgt_std,
    )

    # ---- Split train/val ----
    split = int(0.8 * len(observations))
    train_obs, val_obs = observations[:split], observations[split:]
    train_tgt, val_tgt = targets[:split], targets[split:]

    train_dataset = TensorDataset(
        torch.from_numpy(train_obs), torch.from_numpy(train_tgt)
    )
    val_dataset = TensorDataset(
        torch.from_numpy(val_obs), torch.from_numpy(val_tgt)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False
    )

    print(f'Train: {len(train_dataset)}, Val: {len(val_dataset)}')

    # ---- Create model ----
    model = TrajectoryTransformer(
        input_dim=3,
        output_dim=2,
        d_model=args.d_model,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f'Model parameters: {total_params:,} total, {trainable_params:,} trainable')

    # ---- Optimizer & Scheduler ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    criterion = TrajectoryLoss()

    # ---- Training loop ----
    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        print(f'\n=== Epoch {epoch}/{args.epochs} ===')

        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f'Train: loss={train_metrics["loss"]:.4f} | '
            f'Val: loss={val_metrics["loss"]:.4f}, '
            f'ADE={val_metrics["ade"]:.4f}, FDE={val_metrics["fde"]:.4f}'
        )

        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            save_path = os.path.join(args.output_dir, 'best_model.pt')
            torch.save(model.state_dict(), save_path)
            print(f'  -> Best model saved to {save_path}')

        # Save checkpoint every 20 epochs
        if epoch % 20 == 0:
            ckpt_path = os.path.join(args.output_dir, f'checkpoint_epoch{epoch}.pt')
            torch.save(
                {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                },
                ckpt_path,
            )

    # ---- Export for inference ----
    final_path = os.path.join(args.output_dir, 'xpworld_trajectory_predictor.pt')
    torch.save(model.state_dict(), final_path)
    print(f'\nFinal model saved to {final_path}')
    print('Training complete!')


if __name__ == '__main__':
    main()
