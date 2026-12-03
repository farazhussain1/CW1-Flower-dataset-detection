"""
detect.py - find cantaloupe flowers in photos using a ZERO-SHOT object detector.

"Zero-shot" means: the model was never trained on cantaloupe flowers. It was trained
by Google on millions of internet images + captions, so it understands text like
"a yellow flower" and can draw boxes around matching things in any photo.
That's why we don't need labels for this dataset.

Usage examples:
    python detect.py --limit 10                 # quick test on 10 photos
    python detect.py                            # all unique photos (~311)
    python detect.py --model google/owlv2-base-patch16-ensemble   # stronger model (use a GPU, e.g. Colab)
"""
import argparse
import glob
import os
import re
import time

import pandas as pd
import torch
import torchvision
from PIL import Image, ImageDraw
from transformers import pipeline

DEFAULT_MODEL = "google/owlvit-base-patch32"   # small + fast enough for a laptop CPU
DEFAULT_PROMPTS = ["a yellow flower", "a flower bud"]
DEFAULT_THRESHOLD = 0.15   # boxes the model is less sure about than this are dropped


# ---------------------------------------------------------------------------
# Functions shared with app.py (the web service)
# ---------------------------------------------------------------------------
def load_detector(model_name=DEFAULT_MODEL):
    """Download (first time only, cached afterwards) and load the model."""
    device = 0 if torch.cuda.is_available() else -1  # 0 = first GPU, -1 = CPU
    print(f"Loading {model_name} on {'GPU' if device == 0 else 'CPU'} ...")
    return pipeline("zero-shot-object-detection", model=model_name, device=device)


def detect_flowers(detector, image, prompts=DEFAULT_PROMPTS, threshold=DEFAULT_THRESHOLD, iou=0.5):
    """Run the detector on one PIL image and return a list of boxes.

    Each box is a dict: {"label", "score", "xmin", "ymin", "xmax", "ymax"}.
    Two clean-up steps:
      1. Non-Maximum Suppression (NMS): when several boxes cover the same flower
         (e.g. one from each prompt), keep the highest-scoring one.
      2. Group boxes: the model sometimes draws one big box around a cluster of flowers.
         A box that contains 2 or more other boxes is dropped.
    """
    raw = detector(image, candidate_labels=prompts, threshold=threshold)
    if not raw:
        return []
    boxes = torch.tensor([[d["box"]["xmin"], d["box"]["ymin"], d["box"]["xmax"], d["box"]["ymax"]] for d in raw],
                         dtype=torch.float32)
    scores = torch.tensor([d["score"] for d in raw])
    keep = torchvision.ops.nms(boxes, scores, iou).tolist()

    kept = boxes[keep]
    areas = (kept[:, 2] - kept[:, 0]) * (kept[:, 3] - kept[:, 1])
    lt = torch.max(kept[:, None, :2], kept[None, :, :2])          # intersection top-left
    rb = torch.min(kept[:, None, 2:], kept[None, :, 2:])          # intersection bottom-right
    inter = (rb - lt).clamp(min=0).prod(-1)
    inside = inter / areas[None, :] > 0.8                         # inside[a, b]: box b is (mostly) inside box a
    inside.fill_diagonal_(False)
    group = inside.sum(1) >= 2
    keep = [k for k, g in zip(keep, group.tolist()) if not g]
    return [{"label": raw[i]["label"], "score": round(float(raw[i]["score"]), 3), **raw[i]["box"]} for i in keep]


def draw_boxes(image, dets):
    """Return a copy of the image with the boxes drawn on it."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for d in dets:
        draw.rectangle([d["xmin"], d["ymin"], d["xmax"], d["ymax"]], outline=(255, 40, 40), width=3)
        draw.text((d["xmin"] + 3, max(0, d["ymin"] - 12)), f'{d["score"]:.2f}', fill=(255, 40, 40))
    return out


# ---------------------------------------------------------------------------
# Batch run over the dataset folder
# ---------------------------------------------------------------------------
def find_images(data_dir, all_copies):
    """List every .jpg under */images/. Roboflow saved 2-3 flipped / grey copies of many photos
    (files like IMG..._jpg.rf.<hash>.jpg). Unless --all-copies, keep one copy per original photo."""
    paths = sorted(glob.glob(os.path.join(data_dir, "**", "images", "*.jpg"), recursive=True))
    if all_copies:
        return paths
    seen, unique = set(), []
    for p in paths:
        m = re.match(r"^(.+?)_jpg\.rf\.", os.path.basename(p))
        original = m.group(1) if m else os.path.basename(p)
        if original not in seen:
            seen.add(original)
            unique.append(p)
    return unique


def main():
    ap = argparse.ArgumentParser(description="Zero-shot cantaloupe flower detection")
    ap.add_argument("--data", default="data", help="folder that contains train/ valid/ test/")
    ap.add_argument("--out", default="outputs", help="where results are written")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS, help="what to look for, in plain English")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="minimum confidence (0-1) to keep a box")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N images")
    ap.add_argument("--all-copies", action="store_true", help="also process the Roboflow duplicate copies")
    args = ap.parse_args()

    paths = find_images(args.data, args.all_copies)
    if not paths:
        raise SystemExit(f"No images found under '{args.data}'. Unzip the Kaggle dataset there first (see README).")
    if args.limit:
        paths = paths[: args.limit]
    print(f"{len(paths)} images to process | prompts: {args.prompts} | threshold: {args.threshold}")

    detector = load_detector(args.model)
    img_out = os.path.join(args.out, "detections")
    os.makedirs(img_out, exist_ok=True)

    rows, counts = [], []
    start = time.time()
    for i, path in enumerate(paths, 1):
        image = Image.open(path).convert("RGB")
        dets = detect_flowers(detector, image, args.prompts, args.threshold)
        split = os.path.basename(os.path.dirname(os.path.dirname(path)))  # train / valid / test
        name = os.path.basename(path)
        draw_boxes(image, dets).save(os.path.join(img_out, f"{split}__{name}"))
        for d in dets:
            rows.append({"split": split, "image": name, **d})
        counts.append({"split": split, "image": name, "flowers": len(dets)})
        print(f"[{i}/{len(paths)}] {split}/{name[:40]}...  {len(dets)} flower(s)")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "detections.csv"), index=False)
    counts = pd.DataFrame(counts)
    counts.to_csv(os.path.join(args.out, "flower_counts.csv"), index=False)

    secs = time.time() - start
    print(f"\nDone in {secs:.0f}s ({secs / len(paths):.1f}s per image)")
    print(f"Total boxes: {len(rows)} | average flowers per image: {counts.flowers.mean():.2f}")
    print(f"Annotated images -> {img_out}")
    print(f"Box list         -> {os.path.join(args.out, 'detections.csv')}")


if __name__ == "__main__":
    main()
