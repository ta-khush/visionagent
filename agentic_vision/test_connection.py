"""
Module 1: Test GPT 5.2 connection — text and vision.

Run: python agentic_vision/test_connection.py
  or: python -m agentic_vision.test_connection
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import base64
import io
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont
from agentic_vision.config import OPENAI_API_KEY, MODEL


def load_test_image() -> bytes:
    """Load the user-provided test screenshot."""
    img_path = os.path.join(os.path.dirname(__file__), "screenshots", "test_img.PNG")
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Place your test screenshot at: {img_path}")
    with open(img_path, "rb") as f:
        return f.read()


def img_to_base64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode("utf-8")


def test_text_only(client: OpenAI):
    """Step 1: Confirm the API key and model work."""
    print("=" * 50)
    print("TEST 1: Text-only call")
    print("=" * 50)

    resp = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=200,
        messages=[
            {"role": "user", "content": "Say 'Connection OK' and nothing else."}
        ],
    )
    print(f"Response: {resp.choices[0].message.content}")
    print(f"Model:    {resp.model}")
    print(f"Tokens:   {resp.usage.total_tokens}")
    print()


def test_vision(client: OpenAI, img_bytes: bytes):
    """Step 2: Send an image and ask the model to describe it."""
    print("=" * 50)
    print("TEST 2: Vision call (test_img.PNG)")
    print("=" * 50)

    b64 = img_to_base64(img_bytes)

    resp = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=1500,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a UI analyst. Describe what you see in this "
                            "mobile screen. List every visible element and estimate "
                            "its approximate center (x, y) coordinates."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64}",
                        },
                    },
                ],
            }
        ],
    )
    print(resp.choices[0].message.content)
    print()


def main():
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Load user-provided test screenshot
    img_bytes = load_test_image()
    img = Image.open(io.BytesIO(img_bytes))
    print(f"Loaded test image: {img.size[0]}x{img.size[1]} px\n")

    test_text_only(client)
    test_vision(client, img_bytes)

    print("=" * 50)
    print("Module 1 COMPLETE — API and vision pipeline working.")
    print("=" * 50)


if __name__ == "__main__":
    main()
