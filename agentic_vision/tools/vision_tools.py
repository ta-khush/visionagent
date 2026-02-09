"""
Module 2: Vision Tools — The "Eyes" of the agent.

These functions let the agent programmatically inspect images instead of
guessing from visual appearance. The agent writes Python code that calls
these functions, and we execute that code in a sandbox.

Key idea: the model's job shifts from "tell me where the button is" to
"write code that FINDS where the button is."
"""

import base64
import io
from PIL import Image, ImageDraw, ImageFont


# ─── Loading & Encoding ────────────────────────────────────────────

def load_image(path: str) -> Image.Image:
    """Load an image from a file path."""
    return Image.open(path).convert("RGB")


def load_image_bytes(data: bytes) -> Image.Image:
    """Load an image from raw bytes (e.g., from an API response)."""
    return Image.open(io.BytesIO(data)).convert("RGB")


def img_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL Image to a base64 string for sending to the LLM."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def img_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    """Convert a PIL Image to raw bytes."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# ─── Cropping & Zooming ────────────────────────────────────────────

def zoom_in(img: Image.Image, coord: tuple, size: int = 200) -> Image.Image:
    """
    Crop a square region centered on (x, y).

    This is the most important tool for the agent. When the model isn't
    sure about a UI element, it zooms in to get a closer look — just
    like a human would squint at a screen.

    Args:
        img:   The full screenshot.
        coord: (x, y) center point to zoom into.
        size:  Width/height of the crop in pixels.

    Returns:
        Cropped PIL Image.
    """
    x, y = coord
    half = size // 2
    # Clamp to image bounds
    left = max(0, x - half)
    top = max(0, y - half)
    right = min(img.width, x + half)
    bottom = min(img.height, y + half)
    return img.crop((left, top, right, bottom))


def crop_region(img: Image.Image, bbox: tuple) -> Image.Image:
    """
    Crop an arbitrary rectangular region.

    Args:
        bbox: (left, top, right, bottom) in pixels.
    """
    return img.crop(bbox)


# ─── Drawing & Annotation ──────────────────────────────────────────

def draw_box(img: Image.Image, bbox: tuple, label: str = "",
             color: str = "red", width: int = 4) -> Image.Image:
    """
    Draw a rectangle on the image to highlight a detected element.

    This is the agent's way of "proving" it found something — it draws
    a box around it so you can visually verify.

    Args:
        img:   The image to annotate (a copy is made).
        bbox:  (left, top, right, bottom).
        label: Optional text label above the box.
        color: Outline color.
        width: Line width.

    Returns:
        New annotated PIL Image (original is not modified).
    """
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    draw.rectangle(bbox, outline=color, width=width)

    if label:
        # Draw label with a background for readability
        text_bbox = draw.textbbox((bbox[0], bbox[1] - 25), label)
        draw.rectangle(text_bbox, fill=color)
        draw.text((bbox[0], bbox[1] - 25), label, fill="white")

    return annotated


def draw_point(img: Image.Image, coord: tuple, label: str = "",
               color: str = "red", radius: int = 10) -> Image.Image:
    """
    Draw a circle at a specific point — useful for marking a tap target.

    Args:
        coord: (x, y) center.
    """
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    x, y = coord
    draw.ellipse(
        [x - radius, y - radius, x + radius, y + radius],
        fill=color, outline="white", width=2
    )
    if label:
        draw.text((x + radius + 5, y - 10), label, fill=color)
    return annotated


# ─── Pixel Analysis ────────────────────────────────────────────────

def find_color_regions(img: Image.Image, target_rgb: tuple,
                       tolerance: int = 40) -> list:
    """
    Scan the image for pixels matching a target color.

    This is how the agent finds elements by color — e.g., "find the
    red notification dot" or "find the white button."

    Args:
        target_rgb: (R, G, B) color to search for.
        tolerance:  How far each channel can deviate.

    Returns:
        List of (x, y) coordinates of matching pixels.
    """
    pixels = img.load()
    matches = []
    tr, tg, tb = target_rgb

    for y in range(img.height):
        for x in range(img.width):
            r, g, b = pixels[x, y][:3]
            if (abs(r - tr) <= tolerance and
                abs(g - tg) <= tolerance and
                abs(b - tb) <= tolerance):
                matches.append((x, y))

    return matches


def get_color_centroid(matches: list) -> tuple:
    """
    Given a list of (x, y) pixel matches, return their centroid.

    Useful after find_color_regions() to get the center of a
    colored element (button, icon, dot, etc.).
    """
    if not matches:
        return None
    avg_x = sum(p[0] for p in matches) // len(matches)
    avg_y = sum(p[1] for p in matches) // len(matches)
    return (avg_x, avg_y)


def get_pixel_color(img: Image.Image, coord: tuple) -> tuple:
    """Return the (R, G, B) color at a specific pixel."""
    return img.getpixel(coord)[:3]


def get_image_info(img: Image.Image) -> dict:
    """Return basic metadata about the image."""
    return {
        "width": img.width,
        "height": img.height,
        "mode": img.mode,
        "format": img.format,
    }
