import argparse
import csv
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from data import TrainCrops, ValImages
from model import PlainUNet, ResidualUNet, PretrainedResUNet
from losses import TotalLoss
from metrics import OfficialMetrics


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)                      # folder name under runs/
    p.add_argument("--model", default="residual", choices=["plain", "residual", "pretrained"])
    p.add_argument("--perceptual", type=float, default=0.0)      # weight; 0 = plain L1
    p.add_argument("--iters", type=int, default=30000)           # number of training steps
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--clean-prob", type=float, default=0.0)      # NEW: e.g. 0.1 = 10% clean pairs
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-limit", type=int, default=None)        # e.g. 20 for a quick test
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def build_model(name):
    if name == "plain":
        return PlainUNet()
    if name == "residual":
        return ResidualUNet()
    return PretrainedResUNet()


@torch.no_grad()
def validate(model, loader, metrics):
    model.eval()                                   # measuring mode
    psnr_sum = ssim_sum = 0.0
    for x, y, _ in loader:
        x, y = x.cuda(), y.cuda()
        p, s = metrics(model(x), y)
        psnr_sum += p
        ssim_sum += s
    model.train()                                  # back to training mode
    return psnr_sum / len(loader), ssim_sum / len(loader)


def main():
    args = get_args()
    run_dir = os.path.join("runs", args.name)
    os.makedirs(run_dir, exist_ok=True)

    # --- data (Part 4) ---
    train_loader = DataLoader(TrainCrops("data/train.csv", crop=args.crop,
                                         clean_prob=args.clean_prob),          # NEW
                              batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              drop_last=True, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(ValImages("data/val.csv", limit=args.val_limit),
                            batch_size=1, num_workers=2)

    # --- model, loss, metrics (Parts 5-7); optimizer and schedule (8.2) ---
    model = build_model(args.model).cuda().train()
    loss_fn = TotalLoss(args.perceptual).cuda()
    metrics = OfficialMetrics("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(i, args.iters) / args.iters)))

    # --- log file ---
    log = csv.writer(open(os.path.join(run_dir, "log.csv"), "w", newline="", buffering=1))
    log.writerow(["iter", "train_loss", "val_psnr", "val_ssim", "lr", "minutes"])

    print(f"training '{args.model}' for {args.iters} steps "
          f"(clean_prob {args.clean_prob}) -> {run_dir}")
    best, it, loss_sum, n, t0 = -1.0, 0, 0.0, 0, time.time()
    while it < args.iters:
        for x, y in train_loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)

            # --- one training step (8.1 + 8.2) ---
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            loss = loss_fn(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            it += 1
            loss_sum += loss.item()
            n += 1
            if it % 100 == 0:
                print(f"step {it:6d}   loss {loss_sum / n:.4f}   lr {sched.get_last_lr()[0]:.2e}")

            # --- every val_every steps: measure, log, save ---
            if it % args.val_every == 0 or it == args.iters:
                psnr, ssim = validate(model, val_loader, metrics)
                minutes = (time.time() - t0) / 60
                print(f"   >> validation: PSNR {psnr:.3f} dB   SSIM {ssim:.4f}   ({minutes:.1f} min)")
                log.writerow([it, round(loss_sum / n, 5), round(psnr, 4), round(ssim, 5),
                              sched.get_last_lr()[0], round(minutes, 2)])
                loss_sum, n = 0.0, 0
                ckpt = {"model": model.state_dict(), "args": vars(args), "iter": it, "psnr": psnr}
                torch.save(ckpt, os.path.join(run_dir, "last.pt"))
                if psnr > best:
                    best = psnr
                    torch.save(ckpt, os.path.join(run_dir, "best.pt"))
                    print("      new best -> saved best.pt")

            if it >= args.iters:
                break

    print(f"done. best validation PSNR: {best:.3f} dB (identity baseline: 29.06 dB)")


if __name__ == "__main__":
    main()
