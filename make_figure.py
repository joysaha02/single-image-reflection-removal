import csv

import matplotlib
matplotlib.use("Agg")                        # draw into a file, no screen needed
import matplotlib.pyplot as plt
import torch

from data import ValImages
from evaluate import load_run, BEST

COLUMNS = ["plain", "residual", "r34_perc", "r34_perc_512", "r34_perc_512_clean"]


def to_img(t):
    """(1, 3, H, W) tensor -> (H, W, 3) array for matplotlib."""
    return t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def main():
    rows = list(csv.DictReader(open("runs/per_image_psnr.csv")))
    rows.sort(key=lambda r: float(r[BEST]) - float(r["identity"]), reverse=True)
    picks = rows[:3] + rows[-1:]             # 3 biggest improvements + the worst one

    models = {name: load_run(name)[0] for name in COLUMNS}
    val = ValImages("data/val.csv")

    ncols = len(COLUMNS) + 2                 # input + models + target
    fig, axes = plt.subplots(len(picks), ncols, figsize=(4 * ncols, 4.2 * len(picks)))
    for r, row in enumerate(picks):
        x, y, _ = val[int(row["index"])]
        x, y = x[None].cuda(), y[None].cuda()

        images = [x] + [models[n](x) for n in COLUMNS] + [y]
        labels = ([f"{row['file']}\ninput: {float(row['identity']):.2f} dB"]
                  + [f"{n}: {float(row[n]):.2f} dB" for n in COLUMNS]
                  + ["target (clean)"])

        for c in range(ncols):
            axes[r, c].imshow(to_img(images[c]))
            axes[r, c].set_title(labels[c], fontsize=12)
            axes[r, c].axis("off")

    plt.tight_layout()
    plt.savefig("runs/comparison.png", dpi=100)
    print("saved runs/comparison.png")
    for row in picks:
        print(f"  {row['file']}: input {float(row['identity']):.2f} dB -> {BEST} {float(row[BEST]):.2f} dB")


if __name__ == "__main__":
    main()
