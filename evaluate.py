import csv

import torch
from torch.utils.data import DataLoader

from data import ValImages
from metrics import OfficialMetrics
from train import build_model

RUNS = ["plain", "residual", "r34", "r34_perc", "r34_perc_clean", "r34_perc_512", "r34_perc_512_clean"]
BEST = "r34_perc_512_clean"           # the best run so far (512x512 crops + 5% clean pairs)

def load_run(name):
    ckpt = torch.load(f"runs/{name}/best.pt", map_location="cuda", weights_only=False)
    model = build_model(ckpt["args"]["model"])
    model.load_state_dict(ckpt["model"])
    return model.cuda().eval(), ckpt["iter"], ckpt["psnr"]


@torch.no_grad()
def main():
    models = {}
    for name in RUNS:
        models[name], it, p = load_run(name)
        print(f"loaded {name:18s} (best at step {it}, PSNR {p:.3f})")

    metrics = OfficialMetrics("cuda")
    loader = DataLoader(ValImages("data/val.csv"), batch_size=1, num_workers=2)

    rows = []
    for i, (x, y, path) in enumerate(loader):
        x, y = x.cuda(), y.cuda()
        row = {"index": i, "file": path[0].split("/")[-1]}
        row["identity"] = metrics(x, y)[0]
        for name, model in models.items():
            row[name] = metrics(model(x), y)[0]
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/300 images")

    with open("runs/per_image_psnr.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print("\naverage PSNR over all images:")
    for key in ["identity"] + RUNS:
        print(f"  {key:18s} {sum(r[key] for r in rows) / len(rows):.3f} dB")

    gains = sorted(rows, key=lambda r: r[BEST] - r["identity"], reverse=True)
    print(f"\nbiggest improvements ({BEST} vs identity):")
    for r in gains[:5]:
        print(f"  #{r['index']:3d} {r['file']}: {r['identity']:.2f} -> {r[BEST]:.2f} dB")

    worse = sum(r[BEST] < r["identity"] for r in rows)
    print(f"\nimages where {BEST} is WORSE than copying: {worse} of {len(rows)}")


if __name__ == "__main__":
    main()
