# Single-Image Reflection Removal with a U-Net

This project removes window/glass reflections from a single photo.
The model receives a photo with a reflection (**blended**) and predicts the clean scene behind the glass
(**transmission layer**). It is trained and evaluated on the **OpenRR-5k** dataset.

📄 **Full report:** [report/report.pdf](report/report.pdf)

![Outputs of five models on four validation photos](runs/comparison.png)

*From left to right: input, five of the models (the final model is second from the right), clean target.
Rows 1–3 are the photos the final model improves most; row 4 is the one it damages most.
Photos: OpenRR-5k, CC BY-NC-SA 4.0.*

## Main model

> **The final model is `r34_perc_512_clean`.** The trained models are too large for the repository;
> see [Trained models](#trained-models) to download them.

| | PSNR (dB) | SSIM |
|---|---|---|
| Identity baseline (output = input, no change) | 29.06 | 0.9645 |
| **Final model `r34_perc_512_clean`** | **32.87** | **0.9721** |

**What the final model is:**
- **Network:** a U-Net with an ImageNet-pretrained ResNet-34 encoder (from `segmentation_models_pytorch`).
- **Residual output:** the network predicts a *correction*, and that correction is added to the input photo.
- **Loss:** L1 + 0.1 × VGG-19 perceptual loss.
- **Training crops:** 512×512, batch size 8, for 30,000 steps.
- **5% clean pairs:** 5% of the time the input is replaced by the clean target, which teaches the model to leave clean photos unchanged.

All scores are on the 300 validation images, using the official metric rules: RGB, 8-bit, with a 4-pixel border cropped.

## All runs (in the order they were developed)

| Run folder | What changed vs. the previous idea | Best val PSNR | SSIM | Best step | Images made worse than input (of 300) |
|---|---|---|---|---|---|
| *identity* | no model, output = input | 29.06 | 0.9645 | – | – |
| `plain` | plain U-Net, predicts the clean image directly | 29.02 | 0.9584 | 26k | 121 |
| `residual` | U-Net predicts a correction (residual learning) | 30.28 | 0.9676 | 30k | 39 |
| `r34` | + pretrained ResNet-34 encoder | 31.53 | 0.9694 | 28k | 32 |
| `r34_perc` | + perceptual (VGG-19) loss, weight 0.1 | 31.80 | 0.9706 | 28k | 43 |
| `r34_perc_clean` | + 10% clean pairs (256 crops) | 31.27 | 0.9696 | 22k | 24 |
| `r34_perc_512` | `r34_perc` with 512×512 crops | 32.40 | 0.9715 | 18k | 28 |
| **`r34_perc_512_clean`** | **512 crops + 5% clean pairs (final)** | **32.87** | **0.9721** | **30k** | **22** |

Notes:
- `r34_perc_512` reached 32.40 at step 18k, then became unstable: validation PSNR fell as low as 27.5, and it ended at 29.37. Adding 5% clean pairs (the final model) fixed this, and the final model improved steadily until the last step.
- Each run folder contains:
  - `log.csv`: validation scores every 2,000 steps
  - `train.out`: the full training printout (only in `r34_perc_512` and `r34_perc_512_clean`; the earlier runs kept only `log.csv`)
- Training also saves `best.pt` (the best validation step) and `last.pt` (the last step). These files are not in the repository.

## Trained models

Download `trained_models.zip` from the [Releases page](../../releases) and unzip it in the project folder:

```bash
unzip trained_models.zip
```

This puts the best checkpoint of each of the 7 models in `runs/<name>/best.pt`.

## Project files

| File / folder | Purpose |
|---|---|
| `download_data.py` | Downloads the OpenRR-5k zips from Hugging Face (`qiuzhangTiTi/OpenRR-5k`) into `data/raw/` |
| `prepare_data.py` | Pairs each blended photo with its clean target, writes `data/train.csv` (5,000 pairs) and `data/val.csv` (300 pairs) |
| `data.py` | Data loading: random paired crops, horizontal flips, optional clean pairs (`TrainCrops`); full validation images (`ValImages`) |
| `model.py` | `PlainUNet`, `ResidualUNet`, `PretrainedResUNet` (ResNet-34 encoder) |
| `losses.py` | L1 loss and VGG-19 perceptual loss |
| `metrics.py` | PSNR / SSIM computed the same way as the official script (`official/evaluate.py`) |
| `baseline.py` | Identity baseline (output = input) → 29.06 dB |
| `train.py` | Trains one model; saves to `runs/<name>/` |
| `summarize.py` | Prints the best score of every run from the `log.csv` files |
| `evaluate.py` | Scores all runs on every validation image → `runs/per_image_psnr.csv` |
| `make_figure.py` | Before/after picture of several models → `runs/comparison.png` |
| `diagnose.py` | Extra analysis comparing `r34_perc_clean` with `r34_perc` |
| `official/evaluate.py` | The official evaluation script (reference for `metrics.py`). Not included here: `download_data.py` downloads it from the dataset page; it is also in the [authors' repository](https://github.com/caijie0620/OpenRR-5k) |
| `practice/` | Small learning scripts used while building the project (not needed to reproduce results) |
| `figures/` | Pictures produced by the practice scripts |
| `report/figures/` | Figures for the report (`*_fix2.png` include the final model) |
| `runs/` | Training logs, `comparison.png`, `per_image_psnr.csv` |

## How to reproduce

**Environment used:** Python 3.14, PyTorch 2.10 (CUDA), segmentation-models-pytorch 0.6.0, pyiqa 0.1.16,
matplotlib, Pillow and huggingface_hub, on one NVIDIA RTX 5090 (32 GB).

```bash
pip install -r requirements.txt      # exact versions; see the comment inside for a CUDA build of PyTorch
```

**1. Get the data** (about 4.5 GB):
```bash
python download_data.py
python prepare_data.py
```

**2. Check the baseline:**
```bash
python baseline.py            # identity baseline: 29.06 dB
```

**3. Train.** The first run needs internet access to download the pretrained ResNet-34 and VGG-19 weights.
```bash
# final model (about 64 minutes on an RTX 5090)
python train.py --name r34_perc_512_clean --model pretrained --perceptual 0.1 --crop 512 --clean-prob 0.05

# the other runs (each about 13-19 minutes at 256 crops, about 64 minutes at 512 crops)
python train.py --name plain          --model plain
python train.py --name residual       --model residual
python train.py --name r34            --model pretrained
python train.py --name r34_perc       --model pretrained --perceptual 0.1
python train.py --name r34_perc_clean --model pretrained --perceptual 0.1 --clean-prob 0.1
python train.py --name r34_perc_512   --model pretrained --perceptual 0.1 --crop 512
```
All runs use the defaults for everything else:
- 30,000 steps, batch size 8
- AdamW, learning rate 2e-4, cosine decay to 1%
- bf16 mixed precision, gradient clipping at 1.0
- validation every 2,000 steps

**4. Evaluate and make figures** (`evaluate.py` and `make_figure.py` need a CUDA GPU and the `best.pt` files in `runs/`, from your own training or from [Trained models](#trained-models)):
```bash
python summarize.py           # best score of each run
python evaluate.py            # per-image scores for all runs -> runs/per_image_psnr.csv
python make_figure.py         # before/after picture       -> runs/comparison.png
```

## Limitations

- **No test set with ground truth.** OpenRR-5k provides train (5,000 pairs) and validation (300 pairs) sets; its 100 test images are released without clean targets (they belong to the NTIRE 2026 challenge), so they cannot be scored locally. The validation set is therefore used both to choose the best checkpoint and to report the score, so the reported numbers are somewhat optimistic.
- **Run-to-run randomness.** Two trainings with identical settings reached best scores about 0.8 dB apart (32.11 vs. 32.87 dB), because of random crops and data order. The repeated run was an exploratory run and is not kept in `runs/`.
- **Over-cleaning of almost-clean photos.** On the 8 validation photos that have almost no reflection (input PSNR ≥ 40 dB), the final model lowers the PSNR by 6.36 dB on average (every one of the 7 models makes all 8 of these photos worse). For example, the final model leaves a faint smudge in the sky of `val_0001` (43.08 → 32.30 dB).
- **Ideas that were tried and did not beat the final model** (removed from `runs/`):
  - weighted L1 loss on reflection pixels
  - 512 crops with batch size 4
  - 10% clean pairs at 512 crops
  - training for 60,000 steps (32.68 dB)
  - EMA weight averaging (32.37 dB)

## Dataset and credits

- **Dataset:** [OpenRR-5k](https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-5k) by Cai et al., licensed under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial). The dataset is not included in this repository.
  The figures here show its photos, some of them processed by the models, and stay under the same license.
- **Network:** the U-Net with a ResNet-34 encoder comes from [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch).
- **Metrics:** PSNR and SSIM are computed with [IQA-PyTorch (pyiqa)](https://github.com/chaofengc/IQA-PyTorch).

```bibtex
@inproceedings{cai2025openrr,
  title={Openrr-5k: A large-scale benchmark for reflection removal in the wild},
  author={Cai, Jie and Yang, Kangning and Ouyang, Ling and Fu, Lan and Ding, Jiaming and Shen, Jinglin and Meng, Zibo},
  booktitle={2025 IEEE 8th International Conference on Multimedia Information Processing and Retrieval (MIPR)},
  pages={14--19},
  year={2025},
  organization={IEEE}
}
```
