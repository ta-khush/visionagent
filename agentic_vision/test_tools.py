"""
Module 2: Test the vision tools on the real screenshot.

Run: python agentic_vision/test_tools.py

This demonstrates each tool the agent will have access to.
After running, check the screenshots/ folder for output images.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentic_vision.tools.vision_tools import (
    load_image, img_to_base64, img_to_bytes, get_image_info,
    zoom_in, crop_region, draw_box, draw_point,
    find_color_regions, get_color_centroid, get_pixel_color,
)

SCREENSHOT_DIR = os.path.join(os.path.dirname(__file__), "screenshots")
INPUT_IMG = os.path.join(SCREENSHOT_DIR, "test_img.PNG")


def save(img, name):
    path = os.path.join(SCREENSHOT_DIR, name)
    img.save(path)
    print(f"  Saved: {path}")


def main():
    img = load_image(INPUT_IMG)
    info = get_image_info(img)
    print(f"Image loaded: {info['width']}x{info['height']} ({info['mode']})\n")

    # ── Tool 1: zoom_in ──────────────────────────────────────────
    # Zoom into the approximate center of the Login button.
    # GPT 5.2 guessed (385, 1108) on a 768-wide image.
    # Scale to real 1170-wide: roughly (585, 1680) — but is it right?
    # Let's zoom in and SEE.
    print("TOOL 1: zoom_in — zooming into estimated Login button area")
    scale_x = info["width"] / 768
    scale_y = info["height"] / 1365
    estimated_login = (int(385 * scale_x), int(1108 * scale_y))
    print(f"  Scaled GPT estimate: {estimated_login}")
    zoomed = zoom_in(img, estimated_login, size=400)
    save(zoomed, "tool1_zoom_login.png")

    # ── Tool 2: crop_region ───────────────────────────────────────
    # Crop the entire form area (email + password + login button)
    print("\nTOOL 2: crop_region — cropping the form area")
    form_crop = crop_region(img, (50, 1400, 1120, 2200))
    save(form_crop, "tool2_crop_form.png")

    # ── Tool 3: draw_box ─────────────────────────────────────────
    # Highlight where we THINK the Login button is
    print("\nTOOL 3: draw_box — highlighting estimated Login button")
    annotated = draw_box(img, (300, 1750, 870, 1870), label="Login?", color="lime", width=6)
    save(annotated, "tool3_draw_box.png")

    # ── Tool 4: draw_point ────────────────────────────────────────
    # Mark the center tap target
    print("\nTOOL 4: draw_point — marking estimated tap target")
    annotated2 = draw_point(img, estimated_login, label="GPT guess", color="red", radius=20)
    save(annotated2, "tool4_draw_point.png")

    # ── Tool 5: find_color_regions — find the white Login button ──
    # The Login button is white (#FFFFFF). Let's find all white pixels
    # in the lower portion of the screen.
    print("\nTOOL 5: find_color_regions — scanning for white pixels in button zone")
    button_zone = crop_region(img, (200, 1700, 970, 1900))
    white_pixels = find_color_regions(button_zone, (255, 255, 255), tolerance=20)
    print(f"  Found {len(white_pixels)} white pixels in the button zone")

    if white_pixels:
        centroid = get_color_centroid(white_pixels)
        # Offset back to full-image coordinates
        real_centroid = (centroid[0] + 200, centroid[1] + 1700)
        print(f"  Centroid of white region: {real_centroid}")

        # Draw the measured centroid vs the GPT guess
        comparison = draw_point(img, real_centroid, label="MEASURED", color="lime", radius=15)
        comparison = draw_point(comparison, estimated_login, label="GPT GUESS", color="red", radius=15)
        save(comparison, "tool5_comparison.png")

        # ── Tool 6: get_pixel_color — verify the centroid ────────
        print(f"\nTOOL 6: get_pixel_color — color at measured centroid: "
              f"{get_pixel_color(img, real_centroid)}")
        print(f"  Color at GPT guess:    {get_pixel_color(img, estimated_login)}")

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("Module 2 COMPLETE — All vision tools working.")
    print("Check agentic_vision/screenshots/ for output images.")
    print("=" * 50)


if __name__ == "__main__":
    main()
