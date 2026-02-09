"""
Module 3: The Agentic Vision Loop — Think, Act, Observe.

This is the core of the system. The LLM doesn't guess coordinates —
it writes Python code that MEASURES them. We execute the code and
feed results back until the model reaches a final answer.

Run: python agentic_vision/agents/vision_agent.py

Architecture:
  1. PROMPT  — Send image + task to GPT 5.2
  2. THINK   — GPT reasons about what to do
  3. ACT     — GPT writes Python code in ```python blocks
  4. EXECUTE — We run that code in a sandbox with `img` + tools
  5. OBSERVE — We capture stdout/images, feed back to GPT
  6. REPEAT  — Until GPT outputs a FINAL ANSWER (no more code)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import re
import io
import base64
import numpy as np
from collections import deque
from openai import OpenAI
from PIL import Image, ImageDraw

from agentic_vision.config import OPENAI_API_KEY, MODEL
from agentic_vision.tools.vision_tools import (
    load_image, img_to_base64, img_to_bytes,
    zoom_in, crop_region, draw_box, draw_point,
    find_color_regions, get_color_centroid, get_pixel_color, get_image_info,
)


# ─── Piece 1: The System Prompt ────────────────────────────────────
#
# This is what turns GPT from a "visual guesser" into a "code writer."
# We tell it: you have an `img` variable, you have tools, WRITE CODE.
# We also tell it to output FINAL ANSWER when done so we know to stop.

SYSTEM_PROMPT = """You are a vision analysis agent. You analyze UI screenshots
by writing and running Python code — you NEVER guess coordinates from visual
inspection alone.

## Your Environment

You have these variables and functions available in your code:

- `img` — a PIL Image object of the screenshot (already loaded)
- `zoom_in(img, (x, y), size=200)` — crop a square centered on (x,y)
- `crop_region(img, (left, top, right, bottom))` — crop a rectangle
- `draw_box(img, (l, t, r, b), label="", color="red")` — draw a rectangle overlay
- `draw_point(img, (x, y), label="", color="red")` — draw a dot at a point
- `find_color_regions(img, (R, G, B), tolerance=40)` — find all pixels near a color
- `get_color_centroid(matches)` — get (x,y) center of a list of pixel matches
- `get_pixel_color(img, (x, y))` — get RGB at a pixel
- `get_image_info(img)` — get width, height, mode
- `Image`, `ImageDraw` from PIL are available
- `np` (numpy) is available — use it for array operations on pixels
- `deque` from collections is available
- `save_image(img, name)` — save an image for review (appears in next turn)

## Rules

1. Always start by checking `get_image_info(img)` to know the real dimensions.
2. Write EXACTLY ONE ```python block per response. All your code for this step
   must be in that single block. Multiple blocks will run in separate scopes and
   variables will NOT be shared between them.
3. Use print() to output findings. To investigate a region, zoom_in or crop first.
4. Do NOT write FINAL ANSWER until you have seen successful code execution output
   confirming your measurements. If your code errored, fix it first.
5. VERIFICATION STEP (mandatory): Before giving your final answer, you must:
   a) save_image() an annotated image with your detected element highlighted
   b) ALSO use zoom_in() on your detected center point and save that crop
   c) In the NEXT turn, after seeing those images, confirm the highlight is on
      the correct element. Only then write FINAL ANSWER.
6. When you are confident AND have visually verified your annotated image, write
   CONFIRMED RESULT: followed by your coordinates/result (with NO code block).
   Do NOT use this phrase unless you have verified the annotation is correct.
   If verification fails, write more code to fix it instead.
7. Be precise — use pixel measurements, not visual estimates.
"""


# ─── Piece 2: The Code Parser ──────────────────────────────────────
#
# GPT's response is a mix of English text and ```python code blocks.
# We need to extract JUST the code so we can run it.
# This regex finds everything between ```python and ```.

def extract_code_blocks(text: str) -> list[str]:
    """
    Pull all ```python ... ``` blocks from the LLM response.

    Returns a list of code strings (usually just one per turn).
    """
    pattern = r"```python\s*\n(.*?)```"
    blocks = re.findall(pattern, text, re.DOTALL)
    return blocks


# ─── Piece 3: The Sandbox ──────────────────────────────────────────
#
# This is where the magic happens. We take the code GPT wrote and
# run it with exec(). But we control exactly what's available:
#   - `img` (the screenshot)
#   - our tool functions
#   - PIL basics
#   - a `save_image` helper so GPT can save annotated images
#
# We capture print() output by redirecting stdout.
# We capture saved images in a list.
#
# IMPORTANT: exec() is powerful and dangerous. In production you'd
# use a real sandbox (Docker, gVisor, etc). For learning, this is fine.

def execute_in_sandbox(code: str, img: Image.Image,
                       output_dir: str) -> dict:
    """
    Execute agent-written code in a controlled namespace.

    Args:
        code:       Python source code from the LLM.
        img:        The current PIL Image the agent is working with.
        output_dir: Where to save any images the agent creates.

    Returns:
        dict with:
          - "stdout": captured print output (str)
          - "images": list of (name, PIL Image) saved by the agent
          - "error":  error message if execution failed, else None
    """
    saved_images = []

    def save_image(image: Image.Image, name: str):
        """Helper injected into the sandbox for the agent to save images."""
        path = os.path.join(output_dir, name)
        image.save(path)
        saved_images.append((name, image))
        print(f"[Saved image: {name}]")

    # Build the namespace — everything the agent's code can access
    sandbox_globals = {
        # The image being analyzed
        "img": img,
        # Our vision tools
        "zoom_in": zoom_in,
        "crop_region": crop_region,
        "draw_box": draw_box,
        "draw_point": draw_point,
        "find_color_regions": find_color_regions,
        "get_color_centroid": get_color_centroid,
        "get_pixel_color": get_pixel_color,
        "get_image_info": get_image_info,
        "save_image": save_image,
        # PIL essentials
        "Image": Image,
        "ImageDraw": ImageDraw,
        # Numpy + collections (agent frequently wants these)
        "np": np,
        "deque": deque,
        # Python builtins — give full access so import, etc. work
        "__builtins__": __builtins__,
    }

    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = captured = io.StringIO()

    try:
        exec(code, sandbox_globals)
        stdout = captured.getvalue()
        return {"stdout": stdout, "images": saved_images, "error": None}
    except Exception as e:
        stdout = captured.getvalue()
        return {"stdout": stdout, "images": saved_images, "error": f"{type(e).__name__}: {e}"}
    finally:
        sys.stdout = old_stdout


# ─── Piece 4: The Loop ─────────────────────────────────────────────
#
# This ties it all together. We keep a conversation history (messages),
# send it to GPT, check if the response contains code, execute it,
# feed results back, and repeat.

def run_agent(img: Image.Image, task: str, output_dir: str,
              max_turns: int = 5, verbose: bool = True) -> str:
    """
    Run the full Think-Act-Observe loop.

    Args:
        img:        Screenshot to analyze.
        task:       What to find/do (e.g., "Find the Login button").
        output_dir: Where to save agent output images.
        max_turns:  Safety limit on iterations.
        verbose:    Print each step to the console.

    Returns:
        The agent's final answer string.
    """
    client = OpenAI(api_key=OPENAI_API_KEY)
    os.makedirs(output_dir, exist_ok=True)

    # Encode the image for the API
    b64 = img_to_base64(img)

    # Initialize conversation with system prompt + user task + image
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Task: {task}"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                },
            ],
        },
    ]

    for turn in range(1, max_turns + 1):
        if verbose:
            print(f"\n{'='*60}")
            print(f"  TURN {turn}")
            print(f"{'='*60}")

        # ── THINK: Ask GPT ──
        response = client.chat.completions.create(
            model=MODEL,
            max_completion_tokens=2000,
            messages=messages,
        )

        assistant_msg = response.choices[0].message.content
        messages.append({"role": "assistant", "content": assistant_msg})

        if verbose:
            print(f"\n[GPT RESPONSE]\n{assistant_msg}")

        # ── CHECK: Is there code to execute? ──
        code_blocks = extract_code_blocks(assistant_msg)

        if not code_blocks:
            # No code in response. If it's the confirmed result, we're done.
            if "CONFIRMED RESULT:" in assistant_msg:
                if verbose:
                    print("\n[CONFIRMED RESULT] — Agent finished.")
                return assistant_msg
            # Otherwise, GPT is talking without acting. Nudge it to write code.
            if verbose:
                print("\n[NO CODE] — Nudging agent to continue with code.")
            messages.append({
                "role": "user",
                "content": "You didn't write any code. Please write a ```python block to continue your analysis, or write CONFIRMED RESULT: if you already have a verified answer.",
            })
            continue

        # ── ACT: Execute each code block ──
        all_stdout = []
        all_images = []
        had_errors = False

        for i, code in enumerate(code_blocks):
            if verbose:
                print(f"\n[EXECUTING CODE BLOCK {i+1}]")
                print(code)
                print("[END CODE]")

            result = execute_in_sandbox(code, img, output_dir)

            if result["error"]:
                had_errors = True
                if verbose:
                    print(f"\n[ERROR] {result['error']}")
                all_stdout.append(f"Error: {result['error']}")
            if result["stdout"]:
                if verbose:
                    print(f"\n[STDOUT]\n{result['stdout']}")
                all_stdout.append(result["stdout"])

            all_images.extend(result["images"])

        # ── OBSERVE: Feed results back to GPT ──
        observation_parts = []

        # Always include text output
        stdout_combined = "\n".join(all_stdout).strip()
        if stdout_combined:
            observation_parts.append({
                "type": "text",
                "text": f"Code execution output:\n```\n{stdout_combined}\n```",
            })
        else:
            observation_parts.append({
                "type": "text",
                "text": "Code executed successfully (no print output).",
            })

        # If the agent saved any images, send them back so GPT can see
        for name, saved_img in all_images:
            observation_parts.append({
                "type": "text",
                "text": f"Saved image '{name}':",
            })
            observation_parts.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{img_to_base64(saved_img)}",
                },
            })

        messages.append({"role": "user", "content": observation_parts})

        # ── CHECK: Did GPT already include CONFIRMED RESULT? ──
        # Only stop if the code actually ran successfully.
        if "CONFIRMED RESULT:" in assistant_msg and not had_errors:
            if verbose:
                print("\n[CONFIRMED RESULT DETECTED] — stopping loop.")
            return assistant_msg
        elif "CONFIRMED RESULT:" in assistant_msg and had_errors:
            if verbose:
                print("\n[CONFIRMED RESULT IGNORED] — code had errors, forcing another turn.")

    if verbose:
        print(f"\n[MAX TURNS REACHED ({max_turns})]")
    return assistant_msg


# ─── Main: Run the agent on the test image ─────────────────────────

def main():
    screenshot_dir = os.path.join(os.path.dirname(__file__), "..", "screenshots")
    img_path = os.path.join(screenshot_dir, "test_img.PNG")
    output_dir = os.path.join(screenshot_dir, "agent_output")

    img = load_image(img_path)
    info = get_image_info(img)
    print(f"Loaded: {info['width']}x{info['height']}")

    task = (
        "Find the exact center coordinates of the 'Login' button on this screen. "
        "Use code to measure — do not guess from visual appearance. "
        "Also save an annotated image showing where the button is."
    )

    print(f"\nTask: {task}\n")
    final = run_agent(img, task, output_dir, max_turns=8)

    print("\n" + "=" * 60)
    print("AGENT COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
