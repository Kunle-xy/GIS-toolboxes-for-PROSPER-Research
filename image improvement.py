"""Apply CLAHE to an interactively selected region of a color image."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector

IMAGE_PATH = Path("images/image01.JPG")
OUTPUT_PATH = Path("images/image01_CLAHE.JPG")
CLIP_LIMIT = 8
GRID_SIZE = 16


def show_image(ax, image, title):
    height, width = image.shape[:2]
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), extent=(0, width, height, 0))
    ax.set(title=title, xlabel="X pixel", ylabel="Y pixel", xlim=(0, width), ylim=(height, 0))
    ax.grid(alpha=0.25)


def select_roi(image):
    """Let the user draw or adjust a rectangle, then close the window to apply it."""
    height, width = image.shape[:2]
    fig, ax = plt.subplots(figsize=(18, 12))
    show_image(ax, image, "Select the region for CLAHE\nDrag a rectangle, then close the window")
    roi = None

    def on_select(_press, _release):
        nonlocal roi
        left, right, top, bottom = selector.extents
        x1, x2 = (max(0, min(round(x), width)) for x in sorted((left, right)))
        y1, y2 = (max(0, min(round(y), height)) for y in sorted((top, bottom)))
        roi = (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None
        if roi is not None:
            print(f"Selected ({x1}, {y1}) to ({x2}, {y2}), {x2 - x1} × {y2 - y1} pixels")

    selector = RectangleSelector(
        ax, on_select, useblit=True, button=[1], minspanx=5, minspany=5,
        spancoords="pixels", interactive=True,
    )
    plt.show(block=True)
    return roi


def enhance_roi(image, roi):
    """Adjust the LAB lightness channel inside the rectangle."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = roi
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Select a nonempty rectangle inside the image.")
    region = image[y1:y2, x1:x2]
    lightness, a, b = cv2.split(cv2.cvtColor(region, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=(GRID_SIZE, GRID_SIZE))
    enhanced_lab = cv2.merge((clahe.apply(lightness), a, b))
    result = image.copy()
    result[y1:y2, x1:x2] = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    return result


def show_comparison(original, enhanced, roi):
    x1, y1, x2, y2 = roi
    fig, axes = plt.subplots(1, 2, figsize=(24, 12), constrained_layout=True)
    show_image(axes[0], original, "Original Image")
    show_image(axes[1], enhanced, f"CLAHE Enhanced ROI · Clip {CLIP_LIMIT} · Grid {GRID_SIZE} × {GRID_SIZE}")
    axes[0].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", linewidth=3))
    axes[0].annotate(f"({x1}, {y1})", (x1, y1), va="bottom")
    axes[0].annotate(f"({x2}, {y2})", (x2, y2), ha="right", va="top")
    plt.show(block=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=IMAGE_PATH, help="Input image path")
    parser.add_argument("output", nargs="?", type=Path, help="Output image path")
    args = parser.parse_args()
    output = args.output
    if output is None:
        output = OUTPUT_PATH if args.image == IMAGE_PATH else args.image.with_stem(f"{args.image.stem}_CLAHE")

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not find or read image: {args.image}")
    height, width = image.shape[:2]
    print(f"{args.image}: {width} × {height} pixels")
    roi = select_roi(image)
    if roi is None:
        print("No region selected. No image saved.")
        return

    enhanced = enhance_roi(image, roi)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), enhanced):
        raise OSError(f"Could not save image to {output}")
    print(f"Output saved to {output}")
    show_comparison(image, enhanced, roi)


if __name__ == "__main__":
    main()
