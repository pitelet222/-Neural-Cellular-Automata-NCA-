"""
Training Script for Neural Cellular Automata
Based on "Growing Neural Cellular Automata" - Google Research

Training strategy:
1. Start from seed
2. Run CA for random number of steps
3. Compare to target image
4. Optionally apply damage and regenerate
5. Backprop and optimize
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from config import (
    CA_CONFIG, MODEL_CONFIG, TRAINING_CONFIG, TARGET_CONFIG,
    DEVICE, MODELS_DIR, OUTPUTS_DIR, apply_preset
)
from nca_model import CAModel
from target_generator import create_target
from visualizer import visualize_growth, create_video, plot_loss


class SamplePool:
    """
    Pool of diverse training samples.
    Maintains variety to prevent overfitting to specific growth paths.
    """

    def __init__(self, size=1024):
        self.size = size
        self._pool = []

    def sample(self, batch_size):
        """Sample batch from pool"""
        if len(self._pool) < batch_size:
            # Pool not full yet, return seeds
            return None

        indices = np.random.choice(len(self._pool), batch_size, replace=False)
        return torch.stack([self._pool[i] for i in indices])

    def commit(self, batch):
        """Add samples to pool"""
        for sample in batch:
            if len(self._pool) < self.size:
                self._pool.append(sample.detach().cpu())
            else:
                # Replace random sample
                idx = np.random.randint(0, self.size)
                self._pool[idx] = sample.detach().cpu()


def loss_function(output, target, loss_type='l2'):
    """
    Calculate loss between output and target.

    Args:
        output: [batch, 4, h, w] - first 4 channels (RGBA)
        target: [4, h, w] - target image (RGBA)
        loss_type: 'l1', 'l2', or 'huber'

    Returns:
        loss: Scalar loss value
    """
    # Only compare RGBA channels (first 4)
    output_rgba = output[:, :4, :, :]

    # Expand target to match batch size
    target = target.unsqueeze(0).expand_as(output_rgba)

    if loss_type == 'l1':
        loss = F.l1_loss(output_rgba, target)
    elif loss_type == 'l2':
        loss = F.mse_loss(output_rgba, target)
    elif loss_type == 'huber':
        loss = F.smooth_l1_loss(output_rgba, target)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    return loss


def train_step(model, optimizer, target, pool, step):
    """
    Single training step.

    Args:
        model: CAModel
        optimizer: Optimizer
        target: Target image tensor
        pool: SamplePool
        step: Current training step

    Returns:
        loss: Loss value
        output: Final state for visualization
    """
    # Sample from pool or create seeds
    batch = pool.sample(TRAINING_CONFIG['batch_size'])

    if batch is None:
        # Create new seeds
        batch = CAModel.create_seed(
            batch_size=TRAINING_CONFIG['batch_size'],
            n_channels=CA_CONFIG['n_channels'],
            size=CA_CONFIG['seed_size']
        )
    else:
        batch = batch.to(DEVICE)

    # Random number of growth steps
    n_steps = np.random.randint(
        TRAINING_CONFIG['min_steps'],
        TRAINING_CONFIG['max_steps'] + 1
    )

    # Grow
    output = model(batch, steps=n_steps)

    # Apply damage with some probability
    if np.random.random() < TRAINING_CONFIG['damage_prob']:
        output = CAModel.apply_damage(output)

        # Regenerate after damage
        regen_steps = np.random.randint(
            TRAINING_CONFIG['min_steps'] // 2,
            TRAINING_CONFIG['min_steps']
        )
        output = model(output, steps=regen_steps)

    # Calculate loss
    loss = loss_function(output, target, TRAINING_CONFIG['loss_type'])

    # Backprop
    optimizer.zero_grad()
    loss.backward()

    # Gradient clipping for stability
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    optimizer.step()

    # Commit samples back to pool
    pool.commit(output)

    return loss.item(), output


def train(preset='lizard', n_epochs=None):
    """
    Main training loop.

    Args:
        preset: Preset configuration to use
        n_epochs: Number of training epochs (default from config)
    """
    print("\n" + "="*80)
    print(" NEURAL CELLULAR AUTOMATA TRAINING ".center(80))
    print("="*80)

    # Apply preset
    apply_preset(preset)

    # Create target
    print("\n🎯 Creating target image...")
    target, target_image = create_target()
    print(f"   Target shape: {target.shape}")

    # Create model
    print("\n🧠 Creating model...")
    model = CAModel().to(DEVICE)

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=TRAINING_CONFIG['learning_rate'])

    # Sample pool
    pool = SamplePool(size=TRAINING_CONFIG['pool_size'])

    # Training loop
    if n_epochs is None:
        n_epochs = TRAINING_CONFIG['n_epochs']

    print(f"\n🚀 Starting training for {n_epochs} steps...")
    print(f"   Device: {DEVICE}")
    print(f"   Batch size: {TRAINING_CONFIG['batch_size']}")
    print(f"   Learning rate: {TRAINING_CONFIG['learning_rate']}")
    print(f"   Growth steps: {TRAINING_CONFIG['min_steps']}-{TRAINING_CONFIG['max_steps']}")

    losses = []
    best_loss = float('inf')

    progress = tqdm(range(n_epochs), desc="Training")

    for step in progress:
        # Training step
        loss, output = train_step(model, optimizer, target, pool, step)
        losses.append(loss)

        # Update progress bar
        progress.set_postfix({'loss': f'{loss:.6f}'})

        # Logging
        if (step + 1) % TRAINING_CONFIG['log_interval'] == 0:
            avg_loss = np.mean(losses[-TRAINING_CONFIG['log_interval']:])
            print(f"\nStep {step+1}/{n_epochs} - Loss: {avg_loss:.6f}")

        # Visualization
        if (step + 1) % TRAINING_CONFIG['vis_interval'] == 0:
            print(f"\n📊 Creating visualization...")
            visualize_growth(
                model, target,
                steps=TRAINING_CONFIG['max_steps'],
                save_path=OUTPUTS_DIR / f"growth_step_{step+1}.png"
            )

        # Save model
        if (step + 1) % TRAINING_CONFIG['save_interval'] == 0:
            if loss < best_loss:
                best_loss = loss
                model_path = MODELS_DIR / f"nca_best_{preset}.pt"
                torch.save({
                    'step': step + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss,
                    'config': {
                        'n_channels': CA_CONFIG['n_channels'],
                        'hidden_channels': MODEL_CONFIG['hidden_channels'],
                        'target_emoji': TARGET_CONFIG['emoji'],
                    }
                }, model_path)
                print(f"💾 Saved best model (loss: {loss:.6f})")

    # Final save
    print("\n" + "="*80)
    print(" TRAINING COMPLETE ".center(80))
    print("="*80)

    final_model_path = MODELS_DIR / f"nca_final_{preset}.pt"
    torch.save({
        'step': n_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': losses[-1],
        'losses': losses,
        'config': {
            'n_channels': CA_CONFIG['n_channels'],
            'hidden_channels': MODEL_CONFIG['hidden_channels'],
            'target_emoji': TARGET_CONFIG['emoji'],
        }
    }, final_model_path)

    print(f"\n✅ Final model saved to: {final_model_path}")
    print(f"   Final loss: {losses[-1]:.6f}")
    print(f"   Best loss: {best_loss:.6f}")

    # Plot loss curve
    plot_loss(losses, save_path=OUTPUTS_DIR / "loss_curve.png")

    # Create final video
    print(f"\n🎬 Creating final animation...")
    create_video(
        model, target,
        steps=200,
        save_path=OUTPUTS_DIR / f"final_growth_{preset}.mp4"
    )

    print("\n" + "="*80)
    print(" SUCCESS! ".center(80))
    print("="*80)
    print(f"\n📁 Outputs saved to: {OUTPUTS_DIR}")
    print(f"📁 Models saved to: {MODELS_DIR}")

    return model, losses


def quick_train(preset='lizard', steps=1000):
    """Quick training for testing (fewer steps)"""
    return train(preset=preset, n_epochs=steps)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train Neural Cellular Automata')
    parser.add_argument('--preset', type=str, default='lizard',
                        choices=['lizard', 'flower', 'butterfly', 'fire', 'heart'],
                        help='Preset configuration to use')
    parser.add_argument('--steps', type=int, default=None,
                        help='Number of training steps (default from config)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick training (1000 steps)')

    args = parser.parse_args()

    if args.quick:
        quick_train(preset=args.preset, steps=1000)
    else:
        train(preset=args.preset, n_epochs=args.steps)
