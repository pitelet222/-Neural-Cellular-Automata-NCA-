"""
Visualization utilities for Neural Cellular Automata
Create beautiful animations and plots of CA growth and regeneration.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from IPython.display import HTML
import imageio

from config import CA_CONFIG, VIS_CONFIG, DEVICE, ANIMATIONS_DIR
from nca_model import CAModel


def state_to_rgb(state):
    """
    Convert state tensor to RGB image for visualization.

    Args:
        state: [n_channels, height, width] or [batch, n_channels, height, width]

    Returns:
        rgb: [height, width, 3] or [batch, height, width, 3] numpy array
    """
    if state.dim() == 4:
        # Batch of states
        rgba = state[:, :4, :, :].detach().cpu().numpy()  # [batch, 4, h, w]
        rgba = rgba.transpose(0, 2, 3, 1)  # [batch, h, w, 4]
        rgb = rgba[..., :3]  # Drop alpha channel
    else:
        # Single state
        rgba = state[:4, :, :].detach().cpu().numpy()  # [4, h, w]
        rgba = rgba.transpose(1, 2, 0)  # [h, w, 4]
        rgb = rgba[..., :3]  # Drop alpha channel

    # Clip to valid range
    rgb = np.clip(rgb, 0, 1)

    return rgb


def visualize_state(state, title="CA State", show_alpha=False, ax=None):
    """
    Visualize a single CA state.

    Args:
        state: [n_channels, height, width]
        title: Plot title
        show_alpha: Show alpha channel separately
        ax: Matplotlib axis (creates new if None)
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    # Convert to RGB
    rgb = state_to_rgb(state)

    # Plot
    ax.imshow(rgb)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')

    if show_alpha:
        # Show alpha channel
        alpha = state[3, :, :].detach().cpu().numpy()
        ax_alpha = ax.inset_axes([0.7, 0.7, 0.25, 0.25])
        ax_alpha.imshow(alpha, cmap='gray')
        ax_alpha.set_title('Alpha', fontsize=8)
        ax_alpha.axis('off')

    return ax


def visualize_growth(model, target, steps=100, save_path=None, show_every=10):
    """
    Visualize CA growth from seed to target.

    Args:
        model: CAModel
        target: Target image tensor [4, h, w]
        steps: Number of growth steps
        save_path: Path to save figure
        show_every: Show every N steps
    """
    model.eval()

    # Create seed
    seed = CAModel.create_seed(
        batch_size=1,
        n_channels=CA_CONFIG['n_channels'],
        size=CA_CONFIG['seed_size']
    )

    # Collect states
    states = [seed]
    state = seed

    with torch.no_grad():
        for _ in range(steps):
            state = model(state, steps=1)
            states.append(state)

    # Select states to show
    indices = list(range(0, len(states), show_every))
    if indices[-1] != len(states) - 1:
        indices.append(len(states) - 1)

    n_images = len(indices) + 1  # +1 for target
    n_cols = min(6, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols

    # Create figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*3, n_rows*3))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    axes = axes.flatten()

    # Plot states
    for i, idx in enumerate(indices):
        ax = axes[i]
        state = states[idx]
        rgb = state_to_rgb(state[0])  # First batch item

        ax.imshow(rgb)
        ax.set_title(f'Step {idx}', fontsize=10)
        ax.axis('off')

    # Plot target
    ax = axes[len(indices)]
    target_rgb = state_to_rgb(target)
    ax.imshow(target_rgb)
    ax.set_title('Target', fontsize=10, fontweight='bold')
    ax.axis('off')

    # Hide extra axes
    for i in range(len(indices) + 1, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=VIS_CONFIG['dpi'], bbox_inches='tight')
        print(f"💾 Growth visualization saved to: {save_path}")

    plt.show()

    model.train()


def create_video(model, target, steps=200, save_path=None, fps=30, damage_at=None):
    """
    Create video animation of CA growth.

    Args:
        model: CAModel
        target: Target image tensor
        steps: Number of steps to animate
        save_path: Path to save video
        fps: Frames per second
        damage_at: Apply damage at this step (None = no damage)
    """
    model.eval()

    print(f"🎬 Creating video animation ({steps} steps)...")

    # Create seed
    state = CAModel.create_seed(
        batch_size=1,
        n_channels=CA_CONFIG['n_channels'],
        size=CA_CONFIG['seed_size']
    )

    # Collect frames
    frames = []

    with torch.no_grad():
        for step in range(steps):
            # Apply damage if specified
            if damage_at is not None and step == damage_at:
                state = CAModel.apply_damage(state)
                print(f"💥 Applied damage at step {step}")

            # Grow
            state = model(state, steps=1)

            # Convert to RGB
            rgb = state_to_rgb(state[0])
            rgb_uint8 = (rgb * 255).astype(np.uint8)

            frames.append(rgb_uint8)

    # Save video
    if save_path is None:
        save_path = ANIMATIONS_DIR / "growth.mp4"

    imageio.mimsave(
        save_path,
        frames,
        fps=fps,
        codec='libx264',
        quality=VIS_CONFIG['video_quality']
    )

    print(f"✅ Video saved to: {save_path}")

    model.train()

    return frames


def create_regeneration_demo(model, target, growth_steps=100, damage_step=100,
                              regen_steps=100, save_path=None):
    """
    Create demo showing growth, damage, and regeneration.

    Args:
        model: CAModel
        target: Target image
        growth_steps: Steps to grow initially
        damage_step: When to apply damage
        regen_steps: Steps to regenerate
        save_path: Path to save video
    """
    total_steps = growth_steps + regen_steps

    return create_video(
        model, target,
        steps=total_steps,
        damage_at=damage_step,
        save_path=save_path
    )


def plot_loss(losses, save_path=None):
    """
    Plot training loss curve.

    Args:
        losses: List of loss values
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    ax.plot(losses, linewidth=2, color='#2ecc71')
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Add moving average
    if len(losses) > 100:
        window = 100
        moving_avg = np.convolve(losses, np.ones(window)/window, mode='valid')
        ax.plot(range(window-1, len(losses)), moving_avg,
                linewidth=2, color='#e74c3c', label='Moving Average (100)')
        ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=VIS_CONFIG['dpi'], bbox_inches='tight')
        print(f"💾 Loss plot saved to: {save_path}")

    plt.show()


def create_comparison_grid(model, target, n_samples=4, steps=100, save_path=None):
    """
    Create grid comparing multiple growth trajectories.

    Args:
        model: CAModel
        target: Target image
        n_samples: Number of samples to show
        steps: Growth steps
        save_path: Path to save figure
    """
    model.eval()

    fig, axes = plt.subplots(n_samples, steps // 10 + 2, figsize=(20, n_samples * 2))

    with torch.no_grad():
        for sample_idx in range(n_samples):
            # Create seed
            state = CAModel.create_seed(
                batch_size=1,
                n_channels=CA_CONFIG['n_channels'],
                size=CA_CONFIG['seed_size']
            )

            # Grow and visualize
            step_indices = list(range(0, steps, 10)) + [steps]
            for col_idx, step in enumerate(step_indices):
                if step > 0:
                    state = model(state, steps=10)

                rgb = state_to_rgb(state[0])
                axes[sample_idx, col_idx].imshow(rgb)
                axes[sample_idx, col_idx].axis('off')

                if sample_idx == 0:
                    axes[sample_idx, col_idx].set_title(f'Step {step}', fontsize=8)

            # Show target in last column
            target_rgb = state_to_rgb(target)
            axes[sample_idx, -1].imshow(target_rgb)
            axes[sample_idx, -1].axis('off')
            if sample_idx == 0:
                axes[sample_idx, -1].set_title('Target', fontsize=8, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=VIS_CONFIG['dpi'], bbox_inches='tight')
        print(f"💾 Comparison grid saved to: {save_path}")

    plt.show()

    model.train()


def visualize_channels(state, save_path=None):
    """
    Visualize all channels of a CA state.

    Args:
        state: [n_channels, height, width]
        save_path: Path to save figure
    """
    n_channels = state.shape[0]
    n_cols = 8
    n_rows = (n_channels + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2))
    axes = axes.flatten()

    for i in range(n_channels):
        channel = state[i, :, :].detach().cpu().numpy()
        axes[i].imshow(channel, cmap='viridis')
        axes[i].set_title(f'Channel {i}', fontsize=8)
        axes[i].axis('off')

    # Hide extra axes
    for i in range(n_channels, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=VIS_CONFIG['dpi'], bbox_inches='tight')
        print(f"💾 Channel visualization saved to: {save_path}")

    plt.show()


if __name__ == "__main__":
    from target_generator import create_target

    print("\n" + "="*60)
    print("Testing Visualization")
    print("="*60)

    # Create model and target
    model = CAModel().to(DEVICE)
    target, _ = create_target()

    # Test visualizations
    print("\n📊 Creating growth visualization...")
    visualize_growth(model, target, steps=50)

    print("\n✅ Visualization test complete!")
