import os
import zipfile
from huggingface_hub import HfApi, hf_hub_download

REPO = "qiuzhangTiTi/OpenRR-5k"
OUT = "data/raw"

# 1. Ask Hugging Face which files the dataset repository contains
files = HfApi().list_repo_files(REPO, repo_type="dataset")
print("Files in the repository:")
for f in files:
    print("   ", f)

# 2. Decide which zips we want, and which folder each one goes into
wanted = {
    "train": [f for f in files if f.endswith(".zip") and f.lower().startswith(("train", "trian"))],
    "val":   [f for f in files if f.endswith(".zip") and f.lower().startswith("val")],
}
print("\nWill download:", wanted)

# 3. Download each zip, then unzip it into data/raw/train or data/raw/val
for split, names in wanted.items():
    for name in names:
        print(f"\nDownloading {name} ...")
        local_path = hf_hub_download(REPO, name, repo_type="dataset")
        dest = os.path.join(OUT, split)
        os.makedirs(dest, exist_ok=True)
        print(f"Unzipping into {dest} ...")
        with zipfile.ZipFile(local_path) as z:
            z.extractall(dest)

# 4. Also get the official evaluation script
hf_hub_download(REPO, "evaluate.py", repo_type="dataset", local_dir="official")
print("\nDone.")
