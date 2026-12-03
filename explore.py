"""
explore.py - look at the dataset before doing any ML ("EDA" = exploratory data analysis).

Prints how many images are in each folder, how many are duplicate copies,
and saves a grid of sample photos to outputs/sample_grid.png.

Usage:
    python explore.py
"""
import argparse
import glob
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # save to file, no window needed (works on servers too)
import matplotlib.pyplot as plt
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.data, "**", "images", "*.jpg"), recursive=True))
    if not paths:
        raise SystemExit(f"No images found under '{args.data}'. Unzip the Kaggle dataset there first (see README).")

    # 1) images per split (train / valid / test)
    split_of = lambda p: os.path.basename(os.path.dirname(os.path.dirname(p)))
    print("Images per folder:", dict(Counter(split_of(p) for p in paths)), "| total:", len(paths))

    # 2) duplicate copies. Roboflow names files <original>_jpg.rf.<random>.jpg,
    #    so files that share <original> are flipped / grayscale copies of the same photo.
    originals = Counter(re.match(r"^(.+?)_jpg\.rf\.", os.path.basename(p)).group(1) for p in paths)
    print("Unique original photos:", len(originals))
    print("Copies per photo (copies: how many photos):", dict(sorted(Counter(originals.values()).items())))

    # 3) image sizes and colour mode
    sizes = Counter(Image.open(p).size for p in paths)
    print("Image sizes (width, height):", dict(sizes))

    # 4) save a grid of 12 sample photos
    os.makedirs(args.out, exist_ok=True)
    sample = paths[:: max(1, len(paths) // 12)][:12]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for ax, p in zip(axes.ravel(), sample):
        ax.imshow(Image.open(p))
        ax.set_title(f"{split_of(p)}: {os.path.basename(p)[:22]}", fontsize=8)
        ax.axis("off")
    plt.suptitle("Cantaloupe flower dataset - sample images")
    plt.tight_layout()
    grid = os.path.join(args.out, "sample_grid.png")
    plt.savefig(grid, dpi=90)
    print("Saved sample grid ->", grid)


if __name__ == "__main__":
    main()
