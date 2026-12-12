import csv

import torch
from data import ValImages
from evaluate import load_run

RUN = "r34_perc_clean"          # which model to diagnose
REF = "r34_perc"                # the model we compare against


@torch.no_grad()
def main():
    rows = list(csv.DictReader(open("runs/per_image_psnr.csv")))
    model = load_run(RUN)[0]
    val = ValImages("data/val.csv")

    # 1) Brightness check on the failure image
    row = next(r for r in rows if r["file"] == "val_0134.jpg")
    x, y, _ = val[int(row["index"])]
    out = model(x[None].cuda())[0].clamp(0, 1).cpu()
    print(f"val_0134.jpg: copy {float(row['identity']):.2f} dB | {REF} {float(row[REF]):.2f} dB"
          f" | {RUN} {float(row[RUN]):.2f} dB")
    for name, img in [("input ", x), ("output", out), ("target", y)]:
        r, g, b = img.mean(dim=(1, 2)).tolist()
        print(f"  {name}: brightness {img.mean().item():.3f}   (R {r:.3f}, G {g:.3f}, B {b:.3f})")

    # 2) How many images got clearly worse (more than 1 dB below copying)?
    for name in [REF, RUN]:
        bad = [r for r in rows if float(r[name]) < float(r["identity"]) - 1.0]
        print(f"\n{name}: images more than 1 dB worse than copying: {len(bad)} of {len(rows)}")

    # 3) Strong reflections: the 5 images with the LOWEST copy score
    strong = sorted(rows, key=lambda r: float(r["identity"]))[:5]
    print(f"\nstrongest reflections:      copy    {REF:>8s}   {RUN}")
    for r in strong:
        print(f"  {r['file']}:  {float(r['identity']):6.2f}   {float(r[REF]):8.2f}   {float(r[RUN]):8.2f}")


if __name__ == "__main__":
    main()
