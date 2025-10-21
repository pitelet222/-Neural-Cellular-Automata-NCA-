"""
Target Image Generator
Creates target images for the CA to learn to grow into.
"""

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from config import TARGET_CONFIG, CA_CONFIG, DEVICE, TARGETS_DIR


def emoji_to_image(emoji, size=40):
    """
    Convert emoji to RGBA image.

    Args:
        emoji: Emoji character (e.g., '🦎')
        size: Size of the emoji in pixels

    Returns:
        image: PIL Image (RGBA)
    """
    try:
        # Try to use system emoji font
        # On Windows: Segoe UI Emoji
        # On Mac: Apple Color Emoji
        # On Linux: Noto Color Emoji
        import platform
        system = platform.system()

        if system == 'Windows':
            font_path = 'seguiemj.ttf'  # Segoe UI Emoji
        elif system == 'Darwin':  # macOS
            font_path = '/System/Library/Fonts/Apple Color Emoji.ttc'
        else:  # Linux
            font_path = '/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf'

        font = ImageFont.truetype(font_path, size)
    except:
        # Fallback to default font
        print("⚠️  Could not load emoji font, using fallback")
        font = ImageFont.load_default()

    # Create image with transparent background
    img_size = size + 10
    image = Image.new('RGBA', (img_size, img_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Draw emoji in center
    # Get text bbox for centering
    bbox = draw.textbbox((0, 0), emoji, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    x = (img_size - text_width) // 2 - bbox[0]
    y = (img_size - text_height) // 2 - bbox[1]

    draw.text((x, y), emoji, font=font, embedded_color=True)

    return image


def create_pattern(pattern_type='circle', size=64):
    """
    Create geometric pattern.

    Args:
        pattern_type: Type of pattern ('circle', 'square', 'heart', etc.)
        size: Size of the image

    Returns:
        image: PIL Image (RGBA)
    """
    image = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    center = size // 2
    radius = size // 3

    if pattern_type == 'circle':
        # Draw filled circle
        draw.ellipse(
            [center - radius, center - radius, center + radius, center + radius],
            fill=(255, 0, 0, 255),
            outline=(255, 255, 255, 255),
            width=2
        )

    elif pattern_type == 'square':
        # Draw filled square
        draw.rectangle(
            [center - radius, center - radius, center + radius, center + radius],
            fill=(0, 0, 255, 255),
            outline=(255, 255, 255, 255),
            width=2
        )

    elif pattern_type == 'heart':
        # Draw heart shape (approximate)
        points = []
        for angle in range(0, 360, 5):
            t = np.radians(angle)
            x = 16 * np.sin(t)**3
            y = -(13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t))
            x = center + x * radius / 16
            y = center + y * radius / 16
            points.append((x, y))

        draw.polygon(points, fill=(255, 0, 0, 255), outline=(255, 255, 255, 255))

    return image


def image_to_tensor(image, target_size=None):
    """
    Convert PIL Image to PyTorch tensor.

    Args:
        image: PIL Image (RGBA)
        target_size: Resize to this size (default: grid_size from config)

    Returns:
        tensor: [4, height, width] normalized to [0, 1]
    """
    if target_size is None:
        target_size = CA_CONFIG['grid_size']

    # Resize image
    image = image.resize((target_size, target_size), Image.LANCZOS)

    # Convert to numpy array
    img_array = np.array(image, dtype=np.float32) / 255.0  # Normalize to [0, 1]

    # Convert to tensor: [height, width, 4] -> [4, height, width]
    tensor = torch.from_numpy(img_array).permute(2, 0, 1).to(DEVICE)

    return tensor


def load_custom_image(image_path, target_size=None):
    """
    Load custom image from file.

    Args:
        image_path: Path to image file
        target_size: Resize to this size

    Returns:
        tensor: [4, height, width]
    """
    # Load image
    image = Image.open(image_path)

    # Convert to RGBA if needed
    if image.mode != 'RGBA':
        image = image.convert('RGBA')

    return image_to_tensor(image, target_size)


def create_target():
    """
    Create target image based on configuration.

    Returns:
        target_tensor: [4, grid_size, grid_size]
        target_image: PIL Image for visualization
    """
    target_type = TARGET_CONFIG['target_type']
    grid_size = CA_CONFIG['grid_size']

    if target_type == 'emoji':
        emoji = TARGET_CONFIG['emoji']
        emoji_size = TARGET_CONFIG['emoji_size']
        print(f"🎯 Creating target from emoji: {emoji}")

        image = emoji_to_image(emoji, size=emoji_size)

    elif target_type == 'pattern':
        pattern = TARGET_CONFIG['pattern_type']
        print(f"🎯 Creating target from pattern: {pattern}")

        image = create_pattern(pattern, size=grid_size)

    elif target_type == 'image' and TARGET_CONFIG['image_path']:
        image_path = TARGET_CONFIG['image_path']
        print(f"🎯 Loading target from: {image_path}")

        tensor = load_custom_image(image_path, target_size=grid_size)
        return tensor, Image.open(image_path)

    else:
        raise ValueError(f"Invalid target_type: {target_type}")

    # Convert to tensor
    tensor = image_to_tensor(image, target_size=grid_size)

    # Save target image
    save_path = TARGETS_DIR / f"target_{TARGET_CONFIG['emoji']}.png"
    image.save(save_path)
    print(f"💾 Target saved to: {save_path}")

    return tensor, image


def visualize_target(target_tensor=None, title="Target Image"):
    """
    Visualize target image.

    Args:
        target_tensor: [4, height, width] or None (will create new)
        title: Plot title
    """
    if target_tensor is None:
        target_tensor, _ = create_target()

    # Convert to numpy: [4, h, w] -> [h, w, 4]
    img = target_tensor.cpu().numpy().transpose(1, 2, 0)

    # Plot
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def create_multiple_targets(emojis=['🦎', '🌸', '🦋', '🔥', '❤️']):
    """
    Create multiple target images.

    Args:
        emojis: List of emojis to create targets for

    Returns:
        targets: Dictionary of {emoji: tensor}
    """
    targets = {}

    original_emoji = TARGET_CONFIG['emoji']

    for emoji in emojis:
        TARGET_CONFIG['emoji'] = emoji
        tensor, image = create_target()
        targets[emoji] = tensor

    # Restore original
    TARGET_CONFIG['emoji'] = original_emoji

    print(f"\n✅ Created {len(targets)} targets")
    return targets


def test_target_generation():
    """Test target image generation"""
    print("\n" + "="*60)
    print("Testing Target Image Generation")
    print("="*60)

    # Test emoji
    print("\n📱 Testing emoji targets...")
    emojis = ['🦎', '🌸', '🦋']
    for emoji in emojis:
        TARGET_CONFIG['emoji'] = emoji
        tensor, image = create_target()
        print(f"   {emoji}: {tensor.shape}, min={tensor.min():.3f}, max={tensor.max():.3f}")

    # Test pattern
    print("\n🔷 Testing pattern targets...")
    TARGET_CONFIG['target_type'] = 'pattern'
    for pattern in ['circle', 'square', 'heart']:
        TARGET_CONFIG['pattern_type'] = pattern
        tensor, image = create_target()
        print(f"   {pattern}: {tensor.shape}")

    # Visualize
    print("\n👁️  Visualizing targets...")
    TARGET_CONFIG['target_type'] = 'emoji'
    TARGET_CONFIG['emoji'] = '🦎'
    visualize_target()

    print("\n" + "="*60)
    print("✅ All tests passed!")
    print("="*60)


if __name__ == "__main__":
    test_target_generation()
