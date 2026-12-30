"""Download CIFAR-100, extract the official 'flowers' superclass, clean, deduplicate,
split into train/val/test without leakage, and write dataset_manifest.csv + samples.

Official source: https://www.cs.toronto.edu/~kriz/cifar.html
Citation: A. Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import random
import shutil
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
SAMPLES_DIR = DATA_DIR / "samples"

ARCHIVE_NAME = "cifar-100-python.tar.gz"
ARCHIVE_URLS = [
    "https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
]
ARCHIVE_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
SUPERCLASS = "flowers"
CLASS_META = [
    {"fine_id": 54, "name": "orchid", "zh": "兰花"},
    {"fine_id": 62, "name": "poppy", "zh": "罂粟花（虞美人）"},
    {"fine_id": 70, "name": "rose", "zh": "玫瑰"},
    {"fine_id": 82, "name": "sunflower", "zh": "向日葵"},
    {"fine_id": 92, "name": "tulip", "zh": "郁金香"},
]
FLOWER_FINE_IDS = [c["fine_id"] for c in CLASS_META]
CLASS_ID_BY_FINE = {c["fine_id"]: i for i, c in enumerate(CLASS_META)}
SEED = 42
DHASH_THRESHOLD = 2  # Hamming distance <= 2 is treated as a near-duplicate


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_archive(force: bool = False) -> Path:
    target = RAW_DIR / ARCHIVE_NAME
    extracted = RAW_DIR / "cifar-100-python"
    if target.exists() and md5_file(target) == ARCHIVE_MD5 and extracted.is_dir():
        print(f"[data] using verified local archive: {target}")
        return extracted
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in ARCHIVE_URLS:
        try:
            print(f"[data] downloading {url}")
            tmp = target.with_suffix(".part")
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            got = md5_file(tmp)
            if got != ARCHIVE_MD5:
                raise RuntimeError(f"MD5 mismatch: expected {ARCHIVE_MD5}, got {got}")
            tmp.replace(target)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[data] download failed ({url}): {e}")
    else:
        raise RuntimeError(f"Could not download CIFAR-100 archive: {last_err}")
    with tarfile.open(target, "r:gz") as tf:
        tf.extractall(RAW_DIR)
    print(f"[data] extracted to {extracted}")
    return extracted


def load_pickle(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f, encoding="latin1")


def dhash(pil_img: Image.Image, hash_size: int = 8) -> int:
    """8x8 difference hash -> 64-bit integer."""
    g = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def collect_records(extracted: Path) -> list[dict]:
    meta = load_pickle(extracted / "meta")
    coarse_names = meta["coarse_label_names"]
    coarse_id = coarse_names.index(SUPERCLASS)
    fine_names = meta["fine_label_names"]
    assert [fine_names[i] for i in FLOWER_FINE_IDS] == [c["name"] for c in CLASS_META]

    records: list[dict] = []
    for source_split in ("train", "test"):
        raw = load_pickle(extracted / source_split)
        data = raw["data"]  # (N, 3072) uint8, C x 32 x 32
        fine = raw["fine_labels"]
        coarse = raw["coarse_labels"]
        for idx in range(len(fine)):
            if fine[idx] not in FLOWER_FINE_IDS:
                continue
            assert coarse[idx] == coarse_id, "fine/coarse label inconsistency"
            arr = data[idx].reshape(3, 32, 32).transpose(1, 2, 0)
            img = Image.fromarray(arr, mode="RGB")
            rgb_bytes = arr.tobytes()
            records.append({
                "source_split": source_split,
                "source_index": idx,
                "fine_id": fine[idx],
                "class_id": CLASS_ID_BY_FINE[fine[idx]],
                "class_name": fine_names[fine[idx]],
                "sha256": hashlib.sha256(rgb_bytes).hexdigest(),
                "dhash": dhash(img),
                "width": 32,
                "height": 32,
                "image": img,
            })
    return records


def deduplicate(records: list[dict]) -> tuple[list[dict], dict]:
    """Global exact + near-duplicate clustering BEFORE any train/val/test split."""
    n = len(records)
    # 1) exact SHA-256 dedup
    seen_hash: dict[str, int] = {}
    exact_removed = []
    unique: list[dict] = []
    for r in records:
        if r["sha256"] in seen_hash:
            exact_removed.append(r)
        else:
            seen_hash[r["sha256"]] = len(unique)
            unique.append(r)

    # 2) near-duplicate clustering on dHash (Hamming <= threshold)
    m = len(unique)
    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes = [r["dhash"] for r in unique]
    near_pairs = 0
    for i in range(m):
        hi = hashes[i]
        for j in range(i + 1, m):
            if (hi ^ hashes[j]).bit_count() <= DHASH_THRESHOLD:
                union(i, j)
                near_pairs += 1

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(m):
        clusters[find(i)].append(i)

    # Representative preference: official train first, then smallest source_index.
    kept_indices = set()
    near_removed = []
    for members in clusters.values():
        members.sort(key=lambda i: (0 if unique[i]["source_split"] == "train" else 1,
                                    unique[i]["source_index"]))
        kept_indices.add(members[0])
        for i in members[1:]:
            unique[i]["removed_reason"] = "near_duplicate_dhash"
            near_removed.append(unique[i])

    kept = [unique[i] for i in sorted(kept_indices)]
    stats = {
        "collected_raw": n,
        "exact_duplicates_removed": len(exact_removed),
        "near_duplicate_pairs": near_pairs,
        "near_duplicates_removed": len(near_removed),
        "total_removed": len(exact_removed) + len(near_removed),
        "kept_before_split": len(kept),
        "dhash_threshold": DHASH_THRESHOLD,
    }
    return kept, stats


def split_records(kept: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """Official train -> stratified 80/20 train/val; official test -> test."""
    rng = random.Random(seed)
    official_train = [r for r in kept if r["source_split"] == "train"]
    official_test = [r for r in kept if r["source_split"] == "test"]
    by_class: dict[int, list[dict]] = defaultdict(list)
    for r in official_train:
        by_class[r["class_id"]].append(r)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": list(official_test)}
    for cid in sorted(by_class):
        items = sorted(by_class[cid], key=lambda r: r["source_index"])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * 0.2))
        n_val = min(n_val, len(items) - 1)
        splits["val"].extend(items[:n_val])
        splits["train"].extend(items[n_val:])

    for split in splits:
        splits[split].sort(key=lambda r: (r["class_id"], r["source_index"]))
    return splits


def verify_no_leakage(splits: dict[str, list[dict]]) -> dict:
    names = list(splits)
    sha_sets = {s: {r["sha256"] for r in splits[s]} for s in names}
    hash_sets = {s: {r["dhash"] for r in splits[s]} for s in names}
    exact_overlaps = {}
    near_overlaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            exact_overlaps[f"{a}-{b}"] = len(sha_sets[a] & sha_sets[b])
            near_overlaps[f"{a}-{b}"] = sum(
                1 for h in hash_sets[a] for g in hash_sets[b]
                if (h ^ g).bit_count() <= DHASH_THRESHOLD
            )
    assert all(v == 0 for v in exact_overlaps.values()), f"exact leakage: {exact_overlaps}"
    assert all(v == 0 for v in near_overlaps.values()), f"near-duplicate leakage: {near_overlaps}"
    return {"exact_sha256_overlaps": exact_overlaps, "near_dhash_overlaps": near_overlaps}


def write_outputs(splits: dict[str, list[dict]], stats: dict, extracted: Path) -> None:
    # Clean previous split/sample images so reruns are deterministic
    for split in ("train", "val", "test"):
        shutil.rmtree(SPLITS_DIR / split, ignore_errors=True)
    shutil.rmtree(SAMPLES_DIR, ignore_errors=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    all_samples: list[tuple[dict, Path]] = []
    per_class = defaultdict(lambda: defaultdict(int))
    for split in ("train", "val", "test"):
        for r in splits[split]:
            cls_dir = SPLITS_DIR / split / r["class_name"]
            cls_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{r['class_name']}_{r['source_split']}_{r['source_index']:05d}.png"
            rel = Path("splits") / split / r["class_name"] / fname
            r["image"].save(DATA_DIR / rel)
            manifest_rows.append({
                "split": split,
                "class_id": r["class_id"],
                "fine_id": r["fine_id"],
                "class_name": r["class_name"],
                "class_name_zh": CLASS_META[r["class_id"]]["zh"],
                "source_split": r["source_split"],
                "source_index": r["source_index"],
                "sha256": r["sha256"],
                "dhash": f"{r['dhash']:016x}",
                "width": r["width"],
                "height": r["height"],
                "rel_path": rel.as_posix(),
            })
            per_class[r["class_name"]][split] += 1
            if split == "train":
                all_samples.append((r, DATA_DIR / rel))

    with (DATA_DIR / "dataset_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    # 3 labeled sample images per class (15 >= 10 required)
    sample_rows = []
    chosen = []
    by_cls = defaultdict(list)
    for r, p in all_samples:
        by_cls[r["class_name"]].append((r, p))
    for class_meta in CLASS_META:
        items = sorted(by_cls[class_meta["name"]], key=lambda x: x[0]["source_index"])
        for r, p in items[:3]:
            out = SAMPLES_DIR / p.name
            shutil.copy2(p, out)
            chosen.append((r, out))
            sample_rows.append({
                "sample_file": out.name,
                "class_name": r["class_name"],
                "class_name_zh": class_meta["zh"],
                "split": "train",
                "source_index": r["source_index"],
                "sha256": r["sha256"],
            })
    with (SAMPLES_DIR / "sample_labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sample_rows)

    _make_contact_sheet(chosen)

    class_counts = {}
    for class_meta in CLASS_META:
        c = class_meta["name"]
        class_counts[c] = {
            "fine_id": class_meta["fine_id"],
            "zh": class_meta["zh"],
            "train": per_class[c]["train"],
            "val": per_class[c]["val"],
            "test": per_class[c]["test"],
            "total": sum(per_class[c].values()),
        }
    summary = {
        "dataset": "CIFAR-100 official 'flowers' superclass (5 fine classes)",
        "official_source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "download_url": ARCHIVE_URLS[0],
        "archive_md5": ARCHIVE_MD5,
        "citation": "Alex Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009",
        "license_note": "No SPDX license on official page; academic research use with required citation; "
                        "parent 80M Tiny Images withdrawn by MIT in 2020; non-commercial course use only.",
        "seed": SEED,
        "split_rule": "official train(500/class) -> 80% train / 20% val stratified; official test(100/class) -> test",
        "cleaning": stats,
        "class_counts": class_counts,
        "split_totals": {s: len(splits[s]) for s in ("train", "val", "test")},
        "manifest_rows": len(manifest_rows),
        "sample_images": len(sample_rows),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (DATA_DIR / "dataset_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _make_contact_sheet(chosen: list[tuple[dict, Path]]) -> None:
    scale = 6
    cell_w, cell_h = 32 * scale, 32 * scale + 28
    cols, rows = 5, 3
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    for k, (r, path) in enumerate(chosen):
        x = (k % cols) * cell_w
        y = (k // cols) * cell_h
        img = Image.open(path).convert("RGB").resize((32 * scale, 32 * scale), Image.Resampling.NEAREST)
        canvas.paste(img, (x, y))
        draw.text((x + 6, y + 32 * scale + 6), f"{r['class_name']} #{r['source_index']}", fill=(20, 30, 45))
    canvas.save(SAMPLES_DIR / "samples_contact_sheet.png")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare CIFAR-100 flowers subset with leakage-free splits")
    ap.add_argument("--download", action="store_true", help="download official archive if missing")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if not (RAW_DIR / "cifar-100-python" / "train").exists() and not args.download:
        raise SystemExit("Raw CIFAR-100 not found. Run with --download first.")
    extracted = download_archive(force=False) if args.download else RAW_DIR / "cifar-100-python"
    records = collect_records(extracted)
    kept, stats = deduplicate(records)
    splits = split_records(kept, seed=args.seed)
    stats.update(verify_no_leakage(splits))
    write_outputs(splits, stats, extracted)
    print("[data] done, leakage checks passed.")


if __name__ == "__main__":
    main()
