"""
Neural Cellular Automata Model
Implementation based on "Growing Neural Cellular Automata"

Key concepts:
1. Perception: Cells perceive their neighborhood through convolution
2. Update: Neural network decides how to change cell state
3. Stochastic updates: Only some cells update each step (cell_fire_rate)
4. Residual connections: New state = old state + update
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import CA_CONFIG, MODEL_CONFIG, TRAINING_CONFIG, DEVICE


class CAModel(nn.Module):
    """
    Neural Cellular Automata Model

    Architecture:
    Input (perception) -> Dense Layer -> ReLU -> Dense Layer -> Output (update)

    The model learns to:
    - Grow from a single seed
    - Maintain stable patterns
    - Regenerate after damage
    """

    def __init__(self, n_channels=None, hidden_channels=None):
        super(CAModel, self).__init__()

        # Configuration
        self.n_channels = n_channels or CA_CONFIG['n_channels']
        self.hidden_channels = hidden_channels or MODEL_CONFIG['hidden_channels']
        self.perception_channels = MODEL_CONFIG['perception_channels']

        # Build perception filters (Sobel filters)
        self.perception_filters = self._build_perception_filters()

        # Neural network layers
        # Input: perceived state of cell and neighbors
        # Output: update vector for cell state
        self.fc1 = nn.Linear(self.perception_channels, self.hidden_channels)
        self.fc2 = nn.Linear(self.hidden_channels, self.n_channels, bias=False)

        # Initialize weights
        with torch.no_grad():
            self.fc2.weight.zero_()  # Start with zero updates

        print(f"🧠 CAModel created:")
        print(f"   Channels: {self.n_channels}")
        print(f"   Hidden: {self.hidden_channels}")
        print(f"   Perception: {self.perception_channels}")
        print(f"   Parameters: {sum(p.numel() for p in self.parameters()):,}")

    def _build_perception_filters(self):
        """
        Build Sobel filters for perception.

        Creates 3 filters per channel:
        - Sobel X (horizontal edges)
        - Sobel Y (vertical edges)
        - Identity (cell itself)
        """
        # Sobel X filter
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32) / 8.0

        # Sobel Y filter
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32) / 8.0

        # Identity filter (cell itself)
        identity = torch.tensor([
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]
        ], dtype=torch.float32)

        # Stack filters: [3, 1, 3, 3]
        filters = torch.stack([identity, sobel_x, sobel_y])
        filters = filters.unsqueeze(1)  # Add channel dimension

        # Repeat for each channel: [3*n_channels, 1, 3, 3]
        filters = filters.repeat(self.n_channels, 1, 1, 1)

        return filters.to(DEVICE)

    def perceive(self, x):
        """
        Perception step: Apply Sobel filters to see neighborhood.

        Args:
            x: [batch, n_channels, height, width]

        Returns:
            perception: [batch, 3*n_channels, height, width]
        """
        # Apply perception filters with circular padding
        # This makes the grid "wrap around" at edges
        y = F.conv2d(
            F.pad(x, [1, 1, 1, 1], mode='circular'),
            self.perception_filters,
            groups=self.n_channels
        )
        return y

    def update(self, x, fire_rate=None):
        """
        Update step: Neural network decides how to change cell state.

        Args:
            x: Current state [batch, n_channels, height, width]
            fire_rate: Probability of cell updating (default from config)

        Returns:
            new_state: Updated state [batch, n_channels, height, width]
        """
        if fire_rate is None:
            fire_rate = CA_CONFIG['cell_fire_rate']

        batch, channels, height, width = x.shape

        # 1. Perception: see neighborhood
        perception = self.perceive(x)  # [batch, 3*n_channels, h, w]

        # 2. Reshape for dense layers: [batch*h*w, 3*n_channels]
        y = perception.permute(0, 2, 3, 1)  # [batch, h, w, 3*n_channels]
        y = y.reshape(-1, self.perception_channels)  # [batch*h*w, 3*n_channels]

        # 3. Neural network processes perception
        y = self.fc1(y)
        y = F.relu(y)
        y = self.fc2(y)

        # 4. Reshape back: [batch, h, w, n_channels] -> [batch, n_channels, h, w]
        y = y.reshape(batch, height, width, channels)
        y = y.permute(0, 3, 1, 2)

        # 5. Stochastic update: randomly decide which cells update
        if fire_rate < 1.0:
            # Create random mask
            fire_mask = torch.rand(batch, 1, height, width, device=DEVICE) < fire_rate
            y = y * fire_mask.float()

        # 6. Residual connection: new_state = old_state + update
        x = x + y

        return x

    def get_alive_mask(self, x):
        """
        Determine which cells are "alive" based on alpha channel.

        Args:
            x: State tensor [batch, n_channels, height, width]

        Returns:
            alive_mask: Boolean mask [batch, 1, height, width]
        """
        # Alpha channel is index 3 (RGBA -> index 3 is A)
        alpha = x[:, 3:4, :, :]  # [batch, 1, h, w]

        # Apply max pooling to include neighbors in alive check
        alive = F.max_pool2d(
            alpha,
            kernel_size=3,
            stride=1,
            padding=1
        ) > CA_CONFIG['alive_threshold']

        return alive

    def forward(self, x, steps=1, fire_rate=None):
        """
        Run CA for multiple steps.

        Args:
            x: Initial state [batch, n_channels, height, width]
            steps: Number of update steps
            fire_rate: Probability of cell updating

        Returns:
            final_state: State after steps [batch, n_channels, height, width]
        """
        for _ in range(steps):
            # Get alive mask BEFORE update
            alive_mask = self.get_alive_mask(x)

            # Update
            x = self.update(x, fire_rate)

            # Apply alive mask AFTER update (dead cells stay dead)
            x = x * alive_mask.float()

        return x

    @staticmethod
    def create_seed(batch_size, n_channels, size, grid_size=None):
        """
        Create initial seed state (single cell in center).

        Args:
            batch_size: Number of seeds to create
            n_channels: Number of channels per cell
            size: Size of the seed
            grid_size: Size of the grid

        Returns:
            seed: Initial state [batch, n_channels, grid_size, grid_size]
        """
        if grid_size is None:
            grid_size = CA_CONFIG['grid_size']

        # Create empty grid
        seed = torch.zeros(batch_size, n_channels, grid_size, grid_size, device=DEVICE)

        # Create small seed in center
        center = grid_size // 2
        half_size = size // 2

        # Set RGBA channels for seed
        # R, G, B channels: 0
        # Alpha channel: 1 (fully opaque)
        seed[:, 3:4, center-half_size:center+half_size, center-half_size:center+half_size] = 1.0

        return seed

    @staticmethod
    def apply_damage(x, center=None, radius=None):
        """
        Apply circular damage to the state (set cells to zero).

        Args:
            x: Current state [batch, n_channels, height, width]
            center: (row, col) tuple for damage center (default: random)
            radius: Radius of damage circle (default from config)

        Returns:
            damaged_state: State after damage [batch, n_channels, height, width]
        """
        if radius is None:
            radius = TRAINING_CONFIG['damage_radius']

        batch, channels, height, width = x.shape

        # Random damage center if not specified
        if center is None:
            center = (
                np.random.randint(radius, height - radius),
                np.random.randint(radius, width - radius)
            )

        # Create damage mask (circle)
        y_coords, x_coords = torch.meshgrid(
            torch.arange(height, device=DEVICE),
            torch.arange(width, device=DEVICE),
            indexing='ij'
        )

        distance = torch.sqrt(
            (y_coords - center[0])**2 +
            (x_coords - center[1])**2
        )

        damage_mask = distance > radius  # True where cells survive

        # Apply damage
        damage_mask = damage_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, h, w]
        x = x * damage_mask.float()

        return x


def test_model():
    """Test the CA model"""
    print("\n" + "="*60)
    print("Testing Neural Cellular Automata Model")
    print("="*60)

    # Create model
    model = CAModel().to(DEVICE)

    # Create seed
    seed = CAModel.create_seed(batch_size=4, n_channels=16, size=8)
    print(f"\n✅ Seed created: {seed.shape}")
    print(f"   Non-zero cells: {(seed > 0).sum().item()}")

    # Run CA for a few steps
    print(f"\n🔄 Running CA for 10 steps...")
    state = model(seed, steps=10)
    print(f"✅ Final state: {state.shape}")
    print(f"   Active cells: {(model.get_alive_mask(state)).sum().item()}")

    # Test damage
    print(f"\n💥 Applying damage...")
    damaged = CAModel.apply_damage(state, center=(32, 32), radius=8)
    print(f"✅ Damaged state: {damaged.shape}")
    print(f"   Surviving cells: {(model.get_alive_mask(damaged)).sum().item()}")

    # Test perception
    print(f"\n👁️  Testing perception...")
    perception = model.perceive(seed)
    print(f"✅ Perception: {perception.shape}")

    print("\n" + "="*60)
    print("✅ All tests passed!")
    print("="*60)


if __name__ == "__main__":
    from config import TRAINING_CONFIG
    test_model()
