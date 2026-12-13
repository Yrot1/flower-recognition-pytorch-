"""Download, clean, deduplicate, and split the real flower_photos dataset."""

import csv
import hashlib
import json
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

from dataset import CLASS_NAMES, CLASS_ZH_MAP

DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
DATASET_SOURCE = "TensorFlow Flower Photos (https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz)"
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
MIN_SHORT_SIDE = 64


def compute_md5(file_path: Path) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit difference hash (dHash) on grayscale resized image."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def download_and_extract(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    tgz_path = raw_dir / "flower_photos.tgz"
    extracted_dir = raw_dir / "flower_photos"

    if not tgz_path.exists() or tgz_path.stat().st_size < 200_000_000:
        print(f"Downloading dataset from {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, tgz_path)
        print(f"Downloaded to {tgz_path} ({tgz_path.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"Found existing archive: {tgz_path}")

    if not extracted_dir.exists():
        print(f"Extracting {tgz_path} ...")
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=raw_dir)
    return extracted_dir


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = project_root / "dataset"
    raw_dir = dataset_dir / "raw"
    samples_dir = dataset_dir / "samples"
    demo_test_dir = dataset_dir / "demo_test"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    extracted_dir = download_and_extract(raw_dir)

    seen_md5 = set()
    seen_dhash = set()
    stats = {
        "source_url": DATA_URL,
        "license": "CC-BY 2.0 (Creative Commons Attribution 2.0, as specified in flower_photos/LICENSE.txt)",
        "seed": SEED,
        "split_ratio": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": 1 - TRAIN_RATIO - VAL_RATIO},
        "raw_total": 0,
        "corrupted_removed": 0,
        "too_small_removed": 0,
        "duplicate_md5_removed": 0,
        "duplicate_dhash_removed": 0,
        "clean_total": 0,
        "classes": {},
    }

    clean_records: Dict[str, List[Tuple[Path, str, str, int, int]]] = {c: [] for c in CLASS_NAMES}

    for cls_name in CLASS_NAMES:
        cls_raw_dir = extracted_dir / cls_name
        if not cls_raw_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {cls_raw_dir}")

        for p in sorted(cls_raw_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            stats["raw_total"] += 1

            try:
                with Image.open(p) as img:
                    img.verify()
                with Image.open(p) as img:
                    w, h = img.size
                    if min(w, h) < MIN_SHORT_SIDE:
                        stats["too_small_removed"] += 1
                        continue
                    md5 = compute_md5(p)
                    if md5 in seen_md5:
                        stats["duplicate_md5_removed"] += 1
                        continue
                    dhash = compute_dhash(img)
                    if dhash in seen_dhash:
                        stats["duplicate_dhash_removed"] += 1
                        continue
                    seen_md5.add(md5)
                    seen_dhash.add(dhash)
                    clean_records[cls_name].append((p, md5, dhash, w, h))
            except Exception:
                stats["corrupted_removed"] += 1

    # Clean previous split dirs if re-running
    for split_name in ("train", "val", "test"):
        split_dir = dataset_dir / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cls_name in CLASS_NAMES:
            (split_dir / cls_name).mkdir(parents=True, exist_ok=True)

    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    if demo_test_dir.exists():
        shutil.rmtree(demo_test_dir)
    demo_test_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    manifest_rows = []

    for cls_name in CLASS_NAMES:
        items = clean_records[cls_name]
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        splits = {
            "train": items[:n_train],
            "val": items[n_train : n_train + n_val],
            "test": items[n_train + n_val :],
        }

        stats["classes"][cls_name] = {
            "zh_name": CLASS_ZH_MAP[cls_name],
            "total": n,
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        }
        stats["clean_total"] += n

        for split_name, split_items in splits.items():
            for idx, (src_path, md5, dhash, w, h) in enumerate(split_items, start=1):
                out_name = f"{cls_name}_{split_name}_{idx:04d}.jpg"
                dst_path = dataset_dir / split_name / cls_name / out_name
                with Image.open(src_path) as img:
                    rgb_img = img.convert("RGB")
                    # Saving fresh RGB JPEG strips EXIF metadata cleanly
                    rgb_img.save(dst_path, format="JPEG", quality=95)

                manifest_rows.append(
                    {
                        "filename": f"{split_name}/{cls_name}/{out_name}",
                        "class_name": cls_name,
                        "class_zh": CLASS_ZH_MAP[cls_name],
                        "split": split_name,
                        "md5": md5,
                        "dhash": dhash,
                        "width": w,
                        "height": h,
                        "source": DATASET_SOURCE,
                    }
                )

        # Save 3 clean sample images per class (15 total)
        for s_idx in range(min(3, len(splits["train"]))):
            src_sample = splits["train"][s_idx][0]
            sample_out = samples_dir / f"{cls_name}_{s_idx + 1:02d}.jpg"
            with Image.open(src_sample) as img:
                img.convert("RGB").save(sample_out, format="JPEG", quality=95)

        # Save 1 unseen test image per class for user demo/recording (5 total)
        if splits["test"]:
            demo_src = splits["test"][0][0]
            demo_out = demo_test_dir / f"demo_{cls_name}.jpg"
            with Image.open(demo_src) as img:
                img.convert("RGB").save(demo_out, format="JPEG", quality=95)

    manifest_path = dataset_dir / "dataset_manifest.csv"
    fieldnames = ["filename", "class_name", "class_zh", "split", "md5", "dhash", "width", "height", "source"]
    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Verify zero cross-split leakage
    split_hashes = {"train": set(), "val": set(), "test": set()}
    for row in manifest_rows:
        split_hashes[row["split"]].add(row["dhash"])
    overlap_tv = len(split_hashes["train"] & split_hashes["val"])
    overlap_tt = len(split_hashes["train"] & split_hashes["test"])
    overlap_vt = len(split_hashes["val"] & split_hashes["test"])
    stats["cross_split_dhash_overlap"] = {
        "train_val": overlap_tv,
        "train_test": overlap_tt,
        "val_test": overlap_vt,
    }

    summary_path = models_dir / "data_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("Data preparation complete!")
    print(f"Raw total: {stats['raw_total']}, Clean total: {stats['clean_total']}")
    print(
        f"Removed -> corrupted: {stats['corrupted_removed']}, too_small: {stats['too_small_removed']}, "
        f"dup_md5: {stats['duplicate_md5_removed']}, dup_dhash: {stats['duplicate_dhash_removed']}"
    )
    print(f"Cross-split overlap: {stats['cross_split_dhash_overlap']}")
    print(f"Manifest saved to: {manifest_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
