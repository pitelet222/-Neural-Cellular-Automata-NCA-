"""
Configuration for Neural Cellular Automata
Based on "Growing Neural Cellular Automata" - Google Research
https://distill.pub/2020/growing-ca/
"""

import torch
from pathlib import Path

# ============================================
# PROJECT PATHS
# ============================================
BASE_DIR = Path(__file__).parent
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
TARGETS_DIR = BASE_DIR / "targets"
ANIMATIONS_DIR = BASE_DIR / "animations"

# Create directories
for directory in [OUTPUTS_DIR, MODELS_DIR, TARGETS_DIR, ANIMATIONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================
# HARDWARE CONFIGURATION
# ============================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔥 Using device: {DEVICE}")

# ============================================
# CELLULAR AUTOMATA CONFIGURATION
# ============================================
CA_CONFIG = {
    # Grid dimensions
    'grid_size': 64,  # Size of the grid (64x64)

    # Cell state channels (RGBA + hidden channels)
    'n_channels': 16,  # Total channels per cell (first 4 are RGBA)

    # Perception (how cells "see" their neighbors)
    'perception_type': 'sobel',  # 'sobel' or 'identity'

    # Cell life mechanics
    'cell_fire_rate': 0.5,  # Probability that a cell updates (stochastic updates)
    'alive_threshold': 0.1,  # Minimum alpha to be considered "alive"

    # Initial state
    'seed_size': 8,  # Size of initial seed (single cell in center)
}

# ============================================
# NEURAL NETWORK ARCHITECTURE
# ============================================
MODEL_CONFIG = {
    # Network architecture
    'hidden_channels': 128,  # Number of hidden neurons

    # Activation
    'activation': 'relu',  # 'relu', 'swish', or 'gelu'

    # Update rule
    'use_residual': True,  # Use residual connections (cell + update)

    # Perception
    'perception_channels': 3 * CA_CONFIG['n_channels'],  # 3 Sobel filters per channel
}

# ============================================
# TRAINING CONFIGURATION
# ============================================
TRAINING_CONFIG = {
    # Training parameters
    'n_epochs': 10000,
    'batch_size': 8,  # Number of training samples per batch
    'learning_rate': 2e-3,

    # Training dynamics
    'min_steps': 64,  # Minimum growth steps
    'max_steps': 96,  # Maximum growth steps
    'pool_size': 1024,  # Size of the training pool (sample diversity)

    # Damage simulation
    'damage_prob': 0.5,  # Probability of applying damage during training
    'damage_radius': 8,  # Radius of damage circle

    # Loss function
    'loss_type': 'l2',  # 'l1', 'l2', or 'huber'

    # Logging
    'log_interval': 100,  # Log every N steps
    'save_interval': 1000,  # Save model every N steps
    'vis_interval': 500,  # Create visualization every N steps
}

# ============================================
# TARGET IMAGE CONFIGURATION
# ============================================
TARGET_CONFIG = {
    # Target type
    'target_type': 'emoji',  # 'emoji', 'image', or 'pattern'

    # Emoji options
    'emoji': '🦎',  # Default emoji (lizard - can regenerate!)
    'emoji_size': 40,  # Size of emoji rendering

    # Image options
    'image_path': None,  # Path to custom image

    # Pattern options
    'pattern_type': 'circle',  # 'circle', 'square', 'heart'
}

# ============================================
# VISUALIZATION CONFIGURATION
# ============================================
VIS_CONFIG = {
    # Animation
    'fps': 30,  # Frames per second for animations
    'dpi': 100,  # DPI for saved figures

    # Display
    'show_rgba_only': False,  # Show only RGBA channels or all channels
    'show_alive_mask': True,  # Show which cells are alive

    # Colors
    'background_color': 'black',
    'grid_color': 'gray',

    # Video
    'video_codec': 'libx264',  # Codec for video export
    'video_quality': 8,  # Quality (lower is better, 0-10)
}

# ============================================
# EXPERIMENT PRESETS
# ============================================
PRESETS = {
    'lizard': {
        'description': 'Grow a lizard emoji that can regenerate',
        'emoji': '🦎',
        'n_channels': 16,
        'hidden_channels': 128,
        'min_steps': 64,
        'max_steps': 96,
    },

    'flower': {
        'description': 'Grow a beautiful flower',
        'emoji': '🌸',
        'n_channels': 16,
        'hidden_channels': 96,
        'min_steps': 48,
        'max_steps': 72,
    },

    'butterfly': {
        'description': 'Grow a symmetric butterfly',
        'emoji': '🦋',
        'n_channels': 16,
        'hidden_channels': 128,
        'min_steps': 72,
        'max_steps': 108,
    },

    'fire': {
        'description': 'Growing fire effect',
        'emoji': '🔥',
        'n_channels': 12,
        'hidden_channels': 64,
        'min_steps': 32,
        'max_steps': 64,
    },

    'heart': {
        'description': 'A beating heart',
        'emoji': '❤️',
        'n_channels': 16,
        'hidden_channels': 96,
        'min_steps': 48,
        'max_steps': 80,
    },
}

# ============================================
# ADVANCED FEATURES
# ============================================
ADVANCED_CONFIG = {
    # Multiple targets (sequential learning)
    'multi_target': False,
    'target_sequence': ['🦎', '🌸', '🦋'],

    # Persistent behavior
    'persistent_mode': True,  # Cells continue updating indefinitely

    # Environmental factors
    'add_noise': False,  # Add noise during growth
    'noise_std': 0.01,

    # Evolution
    'evolve_rules': False,  # Evolve the CA rules themselves
}

# ============================================
# HELPER FUNCTIONS
# ============================================
def apply_preset(preset_name):
    """Apply a preset configuration"""
    if preset_name not in PRESETS:
        raise ValueError(f"Preset '{preset_name}' not found. Available: {list(PRESETS.keys())}")

    preset = PRESETS[preset_name]
    TARGET_CONFIG['emoji'] = preset['emoji']
    CA_CONFIG['n_channels'] = preset['n_channels']
    MODEL_CONFIG['hidden_channels'] = preset['hidden_channels']
    TRAINING_CONFIG['min_steps'] = preset['min_steps']
    TRAINING_CONFIG['max_steps'] = preset['max_steps']

    print(f"✅ Applied preset: {preset_name}")
    print(f"   {preset['description']}")

def get_model_name():
    """Generate a unique model name"""
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    emoji = TARGET_CONFIG['emoji']
    return f"nca_{emoji}_{timestamp}"
