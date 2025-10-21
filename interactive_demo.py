"""
Interactive Demo for Neural Cellular Automata
Explore trained models, apply damage, watch regeneration in real-time!
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import argparse

from config import CA_CONFIG, DEVICE, MODELS_DIR, apply_preset
from nca_model import CAModel
from target_generator import create_target
from visualizer import state_to_rgb, create_video


class InteractiveNCA:
    """
    Interactive visualization of Neural Cellular Automata.

    Controls:
    - Click to apply damage
    - Press spacebar to pause/resume
    - Press 'r' to reset
    - Press 's' to save current frame
    """

    def __init__(self, model, target, fps=30):
        self.model = model
        self.target = target
        self.fps = fps

        # Initialize state
        self.reset()

        # Animation control
        self.paused = False
        self.frame_count = 0

        # Setup figure
        self.setup_figure()

    def reset(self):
        """Reset to seed state"""
        self.state = CAModel.create_seed(
            batch_size=1,
            n_channels=CA_CONFIG['n_channels'],
            size=CA_CONFIG['seed_size']
        )
        self.frame_count = 0

    def setup_figure(self):
        """Setup matplotlib figure with controls"""
        self.fig = plt.figure(figsize=(15, 6))

        # Create grid layout
        gs = self.fig.add_gridspec(2, 3, height_ratios=[4, 1])

        # Main CA display
        self.ax_ca = self.fig.add_subplot(gs[0, 0])
        self.ax_ca.set_title('Neural Cellular Automata (Click to Damage)', fontweight='bold')
        self.ax_ca.axis('off')

        # Target display
        self.ax_target = self.fig.add_subplot(gs[0, 1])
        self.ax_target.set_title('Target', fontweight='bold')
        target_rgb = state_to_rgb(self.target)
        self.ax_target.imshow(target_rgb)
        self.ax_target.axis('off')

        # Alpha channel
        self.ax_alpha = self.fig.add_subplot(gs[0, 2])
        self.ax_alpha.set_title('Alive Mask', fontweight='bold')
        self.ax_alpha.axis('off')

        # Control buttons
        self.ax_btn_reset = plt.axes([0.1, 0.05, 0.1, 0.075])
        self.btn_reset = Button(self.ax_btn_reset, 'Reset')
        self.btn_reset.on_clicked(self.on_reset)

        self.ax_btn_pause = plt.axes([0.25, 0.05, 0.1, 0.075])
        self.btn_pause = Button(self.ax_btn_pause, 'Pause')
        self.btn_pause.on_clicked(self.on_pause)

        self.ax_btn_save = plt.axes([0.4, 0.05, 0.1, 0.075])
        self.btn_save = Button(self.ax_btn_save, 'Save Frame')
        self.btn_save.on_clicked(self.on_save)

        self.ax_btn_video = plt.axes([0.55, 0.05, 0.15, 0.075])
        self.btn_video = Button(self.ax_btn_video, 'Record Video')
        self.btn_video.on_clicked(self.on_record)

        # Step counter text
        self.step_text = self.fig.text(0.75, 0.08, 'Step: 0', fontsize=12)

        # Connect mouse click
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

        # Initial display
        self.update_display()

        plt.tight_layout()

    def update_display(self):
        """Update all displays"""
        # CA state
        rgb = state_to_rgb(self.state[0])
        if not hasattr(self, 'im_ca'):
            self.im_ca = self.ax_ca.imshow(rgb)
        else:
            self.im_ca.set_data(rgb)

        # Alive mask
        alive_mask = self.model.get_alive_mask(self.state)[0, 0].cpu().numpy()
        if not hasattr(self, 'im_alpha'):
            self.im_alpha = self.ax_alpha.imshow(alive_mask, cmap='gray')
        else:
            self.im_alpha.set_data(alive_mask)

        # Update step counter
        self.step_text.set_text(f'Step: {self.frame_count}')

        self.fig.canvas.draw()

    def step(self):
        """Single step of CA"""
        if not self.paused:
            with torch.no_grad():
                self.state = self.model(self.state, steps=1)
            self.frame_count += 1
            self.update_display()

    def on_click(self, event):
        """Handle mouse click to apply damage"""
        if event.inaxes == self.ax_ca:
            # Convert click coordinates to grid coordinates
            x, y = int(event.xdata), int(event.ydata)

            if 0 <= x < CA_CONFIG['grid_size'] and 0 <= y < CA_CONFIG['grid_size']:
                # Apply damage at click location
                self.state = CAModel.apply_damage(self.state, center=(y, x), radius=8)
                print(f"💥 Damage applied at ({x}, {y})")
                self.update_display()

    def on_key(self, event):
        """Handle keyboard input"""
        if event.key == ' ':  # Spacebar
            self.on_pause(None)
        elif event.key == 'r':
            self.on_reset(None)
        elif event.key == 's':
            self.on_save(None)

    def on_reset(self, event):
        """Reset button callback"""
        self.reset()
        self.paused = False
        self.btn_pause.label.set_text('Pause')
        self.update_display()
        print("🔄 Reset to seed")

    def on_pause(self, event):
        """Pause button callback"""
        self.paused = not self.paused
        self.btn_pause.label.set_text('Resume' if self.paused else 'Pause')
        print("⏸️  Paused" if self.paused else "▶️  Resumed")

    def on_save(self, event):
        """Save frame button callback"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frame_{timestamp}.png"

        rgb = state_to_rgb(self.state[0])
        plt.imsave(filename, rgb)
        print(f"💾 Frame saved to {filename}")

    def on_record(self, event):
        """Record video button callback"""
        print("🎬 Recording 200-step video...")
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{timestamp}.mp4"

        # Save current state
        saved_state = self.state.clone()

        # Record
        create_video(self.model, self.target, steps=200, save_path=filename)

        # Restore state
        self.state = saved_state
        self.update_display()

        print(f"✅ Video saved to {filename}")

    def run(self):
        """Run the interactive demo"""
        print("\n" + "="*60)
        print(" INTERACTIVE NEURAL CELLULAR AUTOMATA ".center(60))
        print("="*60)
        print("\n📖 Controls:")
        print("   • Click on CA to apply damage")
        print("   • Press SPACE to pause/resume")
        print("   • Press 'R' to reset")
        print("   • Press 'S' to save current frame")
        print("   • Use buttons to record video")
        print("\n🎬 Watch the cells grow and regenerate!")
        print("="*60 + "\n")

        # Animation loop
        from matplotlib.animation import FuncAnimation

        self.anim = FuncAnimation(
            self.fig,
            lambda frame: self.step(),
            interval=1000/self.fps,
            cache_frame_data=False
        )

        plt.show()


def load_model(preset='lizard', model_type='best'):
    """
    Load trained model.

    Args:
        preset: Model preset
        model_type: 'best' or 'final'

    Returns:
        model: Loaded CAModel
        target: Target image
    """
    # Apply preset configuration
    apply_preset(preset)

    # Create target
    target, _ = create_target()

    # Load model
    model_path = MODELS_DIR / f"nca_{model_type}_{preset}.pt"

    if not model_path.exists():
        print(f"⚠️  Model not found: {model_path}")
        print(f"   Training a new model first...")
        from train import quick_train
        model, _ = quick_train(preset=preset, steps=1000)
    else:
        checkpoint = torch.load(model_path, map_location=DEVICE)

        model = CAModel(
            n_channels=checkpoint['config']['n_channels'],
            hidden_channels=checkpoint['config']['hidden_channels']
        ).to(DEVICE)

        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        print(f"✅ Model loaded from: {model_path}")
        print(f"   Training step: {checkpoint['step']}")
        print(f"   Loss: {checkpoint['loss']:.6f}")

    return model, target


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Interactive NCA Demo')
    parser.add_argument('--preset', type=str, default='lizard',
                        choices=['lizard', 'flower', 'butterfly', 'fire', 'heart'],
                        help='Preset to load')
    parser.add_argument('--model', type=str, default='best',
                        choices=['best', 'final'],
                        help='Model type to load')
    parser.add_argument('--fps', type=int, default=30,
                        help='Frames per second')

    args = parser.parse_args()

    # Load model
    model, target = load_model(preset=args.preset, model_type=args.model)

    # Run interactive demo
    demo = InteractiveNCA(model, target, fps=args.fps)
    demo.run()


if __name__ == "__main__":
    main()
