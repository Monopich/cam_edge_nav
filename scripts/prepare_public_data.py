#!/usr/bin/env python3
"""Prepare public datasets into the unified 6-class Cambodia Hazards YOLO format.

Modes:
  1) bootstrap-coco128:
     Downloads Ultralytics' public coco128.zip (no API key needed) and remaps relevant
     street classes (person, motorcycle, bicycle, car, bus, truck, bench, chair, etc.)
     into datasets/cambodia_hazards so you can test training & export immediately.

  2) merge:
     Merges multiple downloaded YOLO-format public datasets (e.g., Roboflow Potholes,
     Open Drains/Manholes, Sidewalk Obstacles/Vendor Carts, IDD Auto-Rickshaws) into one
     clean train/val/test dataset using configs/public_class_map.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = ROOT / "configs" / "public_class_map.json"
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_class_map(path: Path = DEFAULT_MAP) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_label(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def parse_simple_data_yaml(yaml_path: Path) -> list[str]:
    """Extract class names list from a YOLO data.yaml (uses PyYAML if available, regex fallback otherwise)."""
    text = yaml_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text) or {}
        names = data.get("names", [])
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        if isinstance(names, list):
            return [str(x) for x in names]
    except Exception:
        pass

    # Fallback parser for standard `names: ['a', 'b']` or `names:\n  0: a`
    inline = re.search(r"names\s*:\s*\[([^\]]*)\]", text)
    if inline:
        items = [x.strip().strip("'\"") for x in inline.group(1).split(",")]
        return [x for x in items if x]

    block: dict[int, str] = {}
    in_names = False
    for line in text.splitlines():
        if re.match(r"^names\s*:\s*$", line.strip()):
            in_names = True
            continue
        if in_names:
            m_kv = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", line)
            m_list = re.match(r"^\s*-\s*(.+?)\s*$", line)
            if m_kv:
                block[int(m_kv.group(1))] = m_kv.group(2).strip("'\"")
            elif m_list:
                block[len(block)] = m_list.group(1).strip("'\"")
            elif line.strip() and not line.startswith(" "):
                break
    return [block[k] for k in sorted(block)]


def remap_yolo_lines(lines: list[str], id_map: dict[int, int]) -> list[str]:
    """Remap YOLO `cls cx cy w h` lines through id_map, dropping unmapped classes."""
    out: list[str] = []
    for raw in lines:
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            src_id = int(float(parts[0]))
        except ValueError:
            continue
        if src_id not in id_map:
            continue
        coords = parts[1:5]
        out.append(f"{id_map[src_id]} " + " ".join(coords))
    return out


def build_source_id_map(names: list[str], class_map: dict) -> dict[int, int]:
    aliases = {normalize_label(k): int(v) for k, v in class_map["label_aliases"].items()}
    id_map: dict[int, int] = {}
    for idx, raw_name in enumerate(names):
        norm = normalize_label(raw_name)
        if norm in aliases:
            id_map[idx] = aliases[norm]
            continue
        # Substring fallback for messy Roboflow names like "pothole-v2" or "parked_motorbike_side"
        for alias, target in aliases.items():
            if len(alias) >= 4 and alias in norm:
                id_map[idx] = target
                break
    return id_map


def prepare_dirs(out_dir: Path, clean: bool = False) -> None:
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def print_summary(counts: Counter, target_names: dict[str, str], out_dir: Path) -> None:
    print(f"\nDataset written to: {out_dir}")
    print("-" * 52)
    print(f"{'ID':<4} {'Class Name':<22} {'Instances':>10}")
    print("-" * 52)
    for cid in sorted(target_names, key=lambda x: int(x)):
        print(f"{cid:<4} {target_names[cid]:<22} {counts[int(cid)]:>10}")
    print("-" * 52)


def bootstrap_coco128(out_dir: Path, seed: int = 42) -> None:
    cmap = load_class_map()
    id_map = {int(k): int(v) for k, v in cmap["coco_id_to_target"].items()}
    cache_zip = ROOT / "datasets" / "_cache" / "coco128.zip"
    cache_dir = cache_zip.parent / "coco128_extracted"
    cache_zip.parent.mkdir(parents=True, exist_ok=True)

    if not cache_zip.exists():
        print(f"Downloading {COCO128_URL} ...")
        urllib.request.urlretrieve(COCO128_URL, cache_zip)
    if not (cache_dir / "coco128").exists():
        with zipfile.ZipFile(cache_zip, "r") as zf:
            zf.extractall(cache_dir)

    img_dir = cache_dir / "coco128" / "images" / "train2017"
    lbl_dir = cache_dir / "coco128" / "labels" / "train2017"
    images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    rng = random.Random(seed)
    rng.shuffle(images)

    prepare_dirs(out_dir, clean=True)
    counts: Counter = Counter()
    kept_imgs = 0

    for i, img_path in enumerate(images):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        lines = lbl_path.read_text(encoding="utf-8").splitlines() if lbl_path.exists() else []
        mapped = remap_yolo_lines(lines, id_map)
        if not mapped:
            continue
        split = "val" if i % 6 == 0 else "train"
        shutil.copy2(img_path, out_dir / "images" / split / img_path.name)
        (out_dir / "labels" / split / f"{img_path.stem}.txt").write_text("\n".join(mapped) + "\n", encoding="utf-8")
        kept_imgs += 1
        for line in mapped:
            counts[int(line.split()[0])] += 1

    print(f"Bootstrapped {kept_imgs} street-relevant images from COCO128.")
    print_summary(counts, cmap["target_classes"], out_dir)


def merge_public_datasets(sources: list[Path], out_dir: Path, keep_empty: float = 0.1, seed: int = 42) -> None:
    cmap = load_class_map()
    prepare_dirs(out_dir, clean=True)
    rng = random.Random(seed)
    counts: Counter = Counter()
    total_images = 0

    for src in sources:
        yaml_path = src / "data.yaml"
        if not yaml_path.exists():
            raise FileNotFoundError(f"Missing data.yaml in {src}")
        names = parse_simple_data_yaml(yaml_path)
        id_map = build_source_id_map(names, cmap)
        print(f"[{src.name}] Mapped classes: " +
              ", ".join(f"{names[k]} -> {cmap['target_classes'][str(v)]}" for k, v in id_map.items()))

        # Support both Roboflow layout (train/images) and Ultralytics layout (images/train)
        pairs: list[tuple[str, Path, Path]] = []
        for split_alias, dst_split in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
            for img_sub, lbl_sub in (
                (src / split_alias / "images", src / split_alias / "labels"),
                (src / "images" / split_alias, src / "labels" / split_alias),
            ):
                if img_sub.exists():
                    for img_p in sorted(img_sub.iterdir()):
                        if img_p.suffix.lower() in IMAGE_EXTS:
                            pairs.append((dst_split, img_p, lbl_sub / f"{img_p.stem}.txt"))

        for dst_split, img_p, lbl_p in pairs:
            lines = lbl_p.read_text(encoding="utf-8").splitlines() if lbl_p.exists() else []
            mapped = remap_yolo_lines(lines, id_map)
            if not mapped and rng.random() > keep_empty:
                continue
            digest = hashlib.md5(f"{src.name}_{img_p.name}".encode("utf-8")).hexdigest()[:8]
            out_stem = f"{src.name}_{digest}_{img_p.stem}"
            shutil.copy2(img_p, out_dir / "images" / dst_split / f"{out_stem}{img_p.suffix.lower()}")
            (out_dir / "labels" / dst_split / f"{out_stem}.txt").write_text(
                ("\n".join(mapped) + "\n") if mapped else "", encoding="utf-8"
            )
            total_images += 1
            for line in mapped:
                counts[int(line.split()[0])] += 1

    print(f"Merged {total_images} total images across {len(sources)} dataset(s).")
    print_summary(counts, cmap["target_classes"], out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public datasets for Cambodia Edge-Nav")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_boot = sub.add_parser("bootstrap-coco128", help="Download COCO128 and remap to Cambodia hazard classes")
    p_boot.add_argument("--out", type=Path, default=ROOT / "datasets" / "cambodia_hazards")

    p_merge = sub.add_parser("merge", help="Merge multiple YOLO-format public datasets (potholes, drains, motos, etc.)")
    p_merge.add_argument("--sources", type=Path, nargs="+", required=True, help="Paths to YOLO dataset folders")
    p_merge.add_argument("--out", type=Path, default=ROOT / "datasets" / "cambodia_hazards")
    p_merge.add_argument("--keep-empty", type=float, default=0.10, help="Fraction of background images to keep")

    args = parser.parse_args()
    if args.cmd == "bootstrap-coco128":
        bootstrap_coco128(args.out)
    elif args.cmd == "merge":
        merge_public_datasets(args.sources, args.out, keep_empty=args.keep_empty)


if __name__ == "__main__":
    main()
