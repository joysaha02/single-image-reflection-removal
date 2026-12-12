import csv
import os
from PIL import Image

# For each split: (folder of blended inputs, folder of clean targets)
SPLITS = {
    "train": ("data/raw/train/trian_5k/blended", "data/raw/train/trian_5k/transmission_layer"),
    "val":   ("data/raw/val/val_300/blended",    "data/raw/val/transmission_layer"),
}


def list_jpgs(folder):
    """Return the .jpg filenames in a folder, skipping hidden junk like .DS_Store."""
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith(".jpg") and not f.startswith("."))


for split, (input_dir, target_dir) in SPLITS.items():
    inputs = set(list_jpgs(input_dir))
    targets = set(list_jpgs(target_dir))

    # Pair by identical filename: blended/train_0001.jpg <-> transmission_layer/train_0001.jpg
    common = sorted(inputs & targets)
    print(f"[{split}] blended: {len(inputs)}, transmission: {len(targets)}, paired: {len(common)}")
    if inputs - targets:
        print(f"   blended with no target: {sorted(inputs - targets)[:5]}")
    if targets - inputs:
        print(f"   target with no blended: {sorted(targets - inputs)[:5]}")

    # Check that each pair has the same size, then collect the rows
    rows, bad_size = [], 0
    for name in common:
        inp = os.path.join(input_dir, name)
        tgt = os.path.join(target_dir, name)
        w1, h1 = Image.open(inp).size      # reads only the file header: fast
        w2, h2 = Image.open(tgt).size
        if (w1, h1) != (w2, h2):
            bad_size += 1
            continue
        rows.append([inp, tgt, w1, h1])

    # Write the manifest
    out_csv = f"data/{split}.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "target", "width", "height"])
        writer.writerows(rows)

    widths = [r[2] for r in rows]
    heights = [r[3] for r in rows]
    print(f"[{split}] wrote {len(rows)} pairs to {out_csv} "
          f"(skipped {bad_size} with different sizes)")
    print(f"[{split}] width {min(widths)}-{max(widths)}, height {min(heights)}-{max(heights)}\n")
