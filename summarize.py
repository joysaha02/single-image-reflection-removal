import csv
import glob


def main():
    print(f"{'run':14s} {'best PSNR':>10s} {'SSIM':>8s} {'at step':>8s}")
    print(f"{'identity':14s} {29.064:10.3f} {0.9645:8.4f} {'-':>8s}")
    for path in sorted(glob.glob("runs/*/log.csv")):
        rows = list(csv.DictReader(open(path)))
        if not rows:
            continue
        best = max(rows, key=lambda r: float(r["val_psnr"]))
        name = path.split("/")[1]
        print(f"{name:14s} {float(best['val_psnr']):10.3f} {float(best['val_ssim']):8.4f} {best['iter']:>8s}")


if __name__ == "__main__":
    main()
