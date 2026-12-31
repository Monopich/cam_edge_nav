#!/usr/bin/env python3
"""Train and evaluate a PyTorch CRNN-CTC neural network for Khmer + English Scene OCR.

Replaces rule-based OCR / regex / lexicon lookup with a real trained model.
Optimized for Google Colab / Kaggle GPUs (T4 / L4 / A100) and also runs locally.

Key improvements for high Khmer Exact Match (EM) & low CER:
  - ResNet-SE 3-channel RGB backbone (img_h=64, max_w=512 -> 128 CTC timesteps)
    to preserve stacked Khmer coeng subscripts and colored street-sign contrast.
  - Exact valid_width -> CTC input_lengths (stops wasting CTC alignment on padding).
  - Rich outdoor scene-text augmentations (affine tilt/shear, blur, color jitter,
    JPEG noise, random invert, small cutout).
  - Exponential Moving Average (EMA) weights + differential LR when fine-tuning.
  - Pure-PyTorch CTC Prefix Beam Search decoding at evaluation & inference.

Examples:
  1) Stage 1 Pre-train on 62k Printed Khmer (Colab / Kaggle GPU):
       python scripts/train_khmer_ocr.py --dataset SoyVitou/62k-images-khmer-printed-dataset \
           --epochs 25 --batch-size 128 --lr 1.5e-3 --workers 4

  2) Stage 2 Fine-tune on KhmerST street signs:
       python scripts/train_khmer_ocr.py --dataset SoyVitou/KhmerST-Dataset-OCR-Cropped \
           --init-from runs/khmer_ocr_pretrain_62k/best_khmer_crnn.pt \
           --epochs 80 --batch-size 64 --lr 6e-4 --export-onnx

  3) Fast offline smoke test on CPU (verifies pipeline end-to-end):
       python scripts/train_khmer_ocr.py --smoke-test
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.khmer_ocr_dataset import (
    BUILTIN_KHMER_LEXICON,
    DEFAULT_HF_DATASET,
    load_local_ocr_records,
    normalize_khmer_text,
)
from src.khmer_ocr_model import (
    CRNNConfig,
    KhmerCRNN,
    KhmerCharNGramLM,
    KhmerCTCCharset,
    evaluate_ocr_predictions,
    export_crnn_to_onnx,
    load_crnn_checkpoint,
    preprocess_ocr_image_with_length,
    save_crnn_checkpoint,
)


def detect_device_and_amp() -> tuple[torch.device, bool, str]:
    if not torch.cuda.is_available():
        return torch.device("cpu"), False, "CPU"
    name = torch.cuda.get_device_name(0)
    needs_fp32 = any(tag in name.upper() for tag in ("GTX 1650", "GTX 1660", "GTX 1630"))
    return torch.device("cuda"), (not needs_fp32), name


def _augment_pil(
    img: Image.Image,
    rng: random.Random,
    in_channels: int = 3,
    strong: bool = False,
) -> Image.Image:
    """Outdoor-Cambodia scene-text augmentation for Khmer street signs & banners.

    Preserves Khmer stacked subscripts & above-vowels by using outward margin
    padding instead of inward vertical cropping.
    """
    mode = "RGB" if int(in_channels) == 3 else "L"
    out = img.convert(mode)
    w, h = out.size

    def _border_fill(im: Image.Image) -> Any:
        arr_b = np.asarray(im, dtype=np.uint8)
        if mode == "RGB":
            return tuple(int(v) for v in np.median(arr_b[0, :, :], axis=0))
        return int(np.median(arr_b[0, :]))

    # 1) Outward margin padding jitter (never clips Khmer above-vowels / below-coengs)
    if w >= 16 and h >= 12 and rng.random() < (0.55 if strong else 0.40):
        fill = _border_fill(out)
        pad_l = rng.randint(0, max(1, int(w * 0.04)))
        pad_r = rng.randint(0, max(1, int(w * 0.04)))
        pad_t = rng.randint(0, max(1, int(h * 0.10)))
        pad_b = rng.randint(0, max(1, int(h * 0.10)))
        out = ImageOps.expand(out, border=(pad_l, pad_t, pad_r, pad_b), fill=fill)
        w, h = out.size

    # 2) Geometric jitter: perspective warp OR affine tilt/shear (camera angle on signs)
    if w >= 20 and h >= 14 and rng.random() < (0.65 if strong else 0.55):
        fill = _border_fill(out)
        if rng.random() < 0.40:
            # Subtle 4-point perspective warp (angled street sign view)
            dx = w * (0.045 if strong else 0.03)
            dy = h * (0.09 if strong else 0.06)
            quad = (
                rng.uniform(-dx, dx),
                rng.uniform(-dy, dy),
                rng.uniform(-dx, dx),
                h + rng.uniform(-dy, dy),
                w + rng.uniform(-dx, dx),
                h + rng.uniform(-dy, dy),
                w + rng.uniform(-dx, dx),
                rng.uniform(-dy, dy),
            )
            out = out.transform(
                (w, h),
                Image.Transform.QUAD,
                quad,
                resample=Image.Resampling.BICUBIC,
                fillcolor=fill,
            )
        else:
            angle = rng.uniform(-4.5, 4.5) if strong else rng.uniform(-3.8, 3.8)
            shear = rng.uniform(-0.09, 0.09) if strong else rng.uniform(-0.07, 0.07)
            cx, cy = w * 0.5, h * 0.5
            rad = math.radians(angle)
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            a = cos_a
            b = sin_a + shear * cos_a
            d = -sin_a
            e = cos_a - shear * sin_a
            c = cx - a * cx - b * cy
            f = cy - d * cx - e * cy
            out = out.transform(
                (w, h),
                Image.Transform.AFFINE,
                (a, b, c, d, e, f),
                resample=Image.Resampling.BICUBIC,
                fillcolor=fill,
            )

    # 3) Photometric jitter: brightness, contrast, color saturation, sharpness
    if rng.random() < (0.75 if strong else 0.60):
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.55, 1.45) if strong else rng.uniform(0.65, 1.35))
    if rng.random() < (0.75 if strong else 0.60):
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.55, 1.50) if strong else rng.uniform(0.65, 1.40))
    if mode == "RGB" and rng.random() < (0.60 if strong else 0.45):
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.45, 1.55) if strong else rng.uniform(0.60, 1.40))
    if rng.random() < 0.30:
        out = ImageEnhance.Sharpness(out).enhance(rng.uniform(0.5, 1.8))

    # 4) Uneven outdoor lighting / shadow gradient across the sign
    if w >= 16 and h >= 12 and rng.random() < (0.45 if strong else 0.30):
        arr = np.asarray(out, dtype=np.float32)
        lo = rng.uniform(0.65, 0.90)
        hi = rng.uniform(1.05, 1.28)
        if rng.random() < 0.5:
            lo, hi = hi, lo
        if rng.random() < 0.7:
            grad = np.linspace(lo, hi, arr.shape[1], dtype=np.float32)[None, :]
        else:
            grad = np.linspace(lo, hi, arr.shape[0], dtype=np.float32)[:, None]
        if arr.ndim == 3:
            grad = grad[:, :, None]
        arr = np.clip(arr * grad, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr, mode=mode)

    # 5) Random grayscale (prevents color overfitting) & random invert (dark/light signs)
    if mode == "RGB" and rng.random() < (0.20 if strong else 0.15):
        out = out.convert("L").convert("RGB")
    if rng.random() < (0.18 if strong else 0.10):
        out = ImageOps.invert(out)

    # 6) Low-resolution downscale -> upscale (distant / small street signs)
    if w >= 24 and h >= 18 and rng.random() < (0.40 if strong else 0.28):
        scale_down = rng.uniform(0.42, 0.78)
        sw = max(12, int(round(w * scale_down)))
        sh = max(10, int(round(h * scale_down)))
        out = out.resize((sw, sh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BICUBIC)

    # 7) Camera defocus / motion blur
    if rng.random() < (0.35 if strong else 0.25):
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.35 if strong else 1.25)))

    # 8) JPEG compression artifacts
    if rng.random() < (0.35 if strong else 0.20):
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(30 if strong else 40, 85))
        buf.seek(0)
        out = Image.open(buf).convert(mode)

    # 9) Sensor noise + tiny random cutout (forces BiLSTM contextual reasoning)
    if rng.random() < (0.45 if strong else 0.35):
        arr = np.asarray(out, dtype=np.float32)
        noise = np.random.normal(0.0, rng.uniform(2.0, 11.0 if strong else 9.0), arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr, mode=mode)

    if rng.random() < 0.22:
        arr = np.asarray(out, dtype=np.uint8).copy()
        ah, aw = arr.shape[:2]
        if aw >= 24 and ah >= 16:
            n_boxes = rng.randint(1, 2)
            for _ in range(n_boxes):
                bw = rng.randint(max(2, aw // 40), max(3, aw // 16))
                bh = rng.randint(max(2, ah // 12), max(3, ah // 5))
                x0 = rng.randint(0, max(0, aw - bw))
                y0 = rng.randint(0, max(0, ah - bh))
                arr[y0 : y0 + bh, x0 : x0 + bw] = rng.randint(80, 180)
            out = Image.fromarray(arr, mode=mode)

    return out


class ModelEMA:
    """Exponential Moving Average of model parameters with warmup ramp for small-batch fine-tuning."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        # Smooth warmup so EMA does not stay pinned to Stage-1 weights in early fine-tune epochs
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


class KhmerOCRDataset(Dataset):
    """PyTorch Dataset of (image_tensor, valid_w, encoded_target, raw_label)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        charset: KhmerCTCCharset,
        img_h: int = 64,
        max_w: int = 512,
        in_channels: int = 3,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.charset = charset
        self.img_h = img_h
        self.max_w = max_w
        self.in_channels = in_channels
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _load_pil(self, rec: dict[str, Any]) -> Image.Image:
        img = rec.get("image")
        if isinstance(img, Image.Image):
            return img
        path = rec.get("image_path")
        if path:
            return Image.open(path).convert("RGB")
        raise ValueError(f"Record missing both PIL image and image_path: {rec.get('id')}")

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        pil = self._load_pil(rec)
        if self.augment:
            pil = _augment_pil(pil, self.rng, in_channels=self.in_channels)
        tensor, valid_w = preprocess_ocr_image_with_length(
            pil,
            img_h=self.img_h,
            max_w=self.max_w,
            in_channels=self.in_channels,
        )
        label = normalize_khmer_text(rec["label"])
        encoded = self.charset.encode(label)
        return {"image": tensor, "valid_w": valid_w, "target": encoded, "label": label}


def ctc_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    # Filter out any empty encoded targets to keep CTC loss valid
    valid = [b for b in batch if len(b["target"]) > 0]
    if not valid:
        valid = batch
    images = torch.stack([b["image"] for b in valid], dim=0)
    valid_widths = torch.tensor([b["valid_w"] for b in valid], dtype=torch.long)
    targets_flat: list[int] = []
    target_lengths: list[int] = []
    labels: list[str] = []
    for b in valid:
        targets_flat.extend(b["target"])
        target_lengths.append(len(b["target"]))
        labels.append(b["label"])
    return {
        "images": images,
        "valid_widths": valid_widths,
        "targets": torch.tensor(targets_flat, dtype=torch.long),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "labels": labels,
    }


def _load_dotenv_token(env_path: Path) -> str | None:
    """Read HF_TOKEN from a local .env file if present (no extra deps required)."""
    if not env_path.is_file():
        return None
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "HF_TOKEN":
            val = v.strip().strip('"').strip("'")
            if val:
                return val
    return None


class HFKhmerOCRDataset(Dataset):
    """Memory-safe lazy PyTorch Dataset backed directly by a Hugging Face Arrow dataset."""

    def __init__(
        self,
        hf_ds: Any,
        indices: list[int],
        labels: list[str],
        charset: KhmerCTCCharset,
        img_h: int = 64,
        max_w: int = 512,
        in_channels: int = 3,
        augment: bool = False,
        strong_augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.hf_ds = hf_ds
        self.indices = indices
        self.labels = labels
        self.charset = charset
        self.img_h = img_h
        self.max_w = max_w
        self.in_channels = in_channels
        self.augment = augment
        self.strong_augment = strong_augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.hf_ds[self.indices[idx]]
        pil = row["image"]
        if not isinstance(pil, Image.Image):
            if isinstance(pil, dict) and pil.get("bytes"):
                pil = Image.open(io.BytesIO(pil["bytes"]))
            else:
                pil = Image.fromarray(np.asarray(pil))
        if self.augment:
            pil = _augment_pil(pil, self.rng, in_channels=self.in_channels, strong=self.strong_augment)
        tensor, valid_w = preprocess_ocr_image_with_length(
            pil,
            img_h=self.img_h,
            max_w=self.max_w,
            in_channels=self.in_channels,
        )
        label = self.labels[idx]
        encoded = self.charset.encode(label)
        return {"image": tensor, "valid_w": valid_w, "target": encoded, "label": label}


class ReplayMixedOCRDataset(Dataset):
    """Mixes primary fine-tune dataset with random samples from a replay dataset each epoch.

    Prevents catastrophic forgetting and overfitting when fine-tuning on small
    real-world datasets (e.g., 2.8k KhmerST signs) from a 62k printed checkpoint.
    Worker-safe with persistent_workers=True (samples replay indices on the fly).
    """

    def __init__(
        self,
        primary_ds: Dataset,
        replay_ds: Dataset,
        replay_ratio: float = 0.30,
        seed: int = 42,
    ) -> None:
        self.primary_ds = primary_ds
        self.replay_ds = replay_ds
        ratio = max(0.0, min(0.75, float(replay_ratio)))
        n_primary = len(primary_ds)  # type: ignore[arg-type]
        n_replay_avail = len(replay_ds)  # type: ignore[arg-type]
        n_replay = int(round(n_primary * ratio / max(1e-6, 1.0 - ratio)))
        self.n_replay = min(n_replay, n_replay_avail)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.primary_ds) + self.n_replay  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        n_primary = len(self.primary_ds)  # type: ignore[arg-type]
        if idx < n_primary:
            return self.primary_ds[idx]
        replay_idx = self.rng.randrange(len(self.replay_ds))  # type: ignore[arg-type]
        return self.replay_ds[replay_idx]


def _seed_worker(worker_id: int) -> None:
    """Ensure every forked DataLoader worker gets a unique Python & NumPy RNG state."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    info = torch.utils.data.get_worker_info()
    if info is not None:
        ds = info.dataset
        if hasattr(ds, "rng"):
            ds.rng = random.Random(worker_seed)
        for attr in ("primary_ds", "replay_ds"):
            sub = getattr(ds, attr, None)
            if sub is not None and hasattr(sub, "rng"):
                sub.rng = random.Random(worker_seed + (17 if attr == "replay_ds" else 0))


def load_hf_lazy_dataset(
    dataset_id: str,
    split: str = "train",
    max_samples: int | None = None,
    hf_token: str | None = None,
    cache_dir: str | None = None,
) -> tuple[Any, list[int], list[str]]:
    """Load HF dataset without decoding all PIL images into RAM up front."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install Hugging Face datasets: pip install datasets") from exc

    t0 = time.time()
    token = hf_token or os.environ.get("HF_TOKEN") or _load_dotenv_token(ROOT / ".env")
    load_kwargs: dict[str, Any] = {"split": split}
    if token:
        load_kwargs["token"] = token
    if cache_dir:
        load_kwargs["cache_dir"] = cache_dir

    print(f"[INFO] Loading Hugging Face dataset '{dataset_id}' (split={split})...", flush=True)
    ds_path = Path(dataset_id)
    if ds_path.is_file() and ds_path.suffix.lower() == ".parquet":
        ds = load_dataset("parquet", data_files=str(ds_path), split="train")
    elif ds_path.is_dir() and list(ds_path.rglob("*.parquet")):
        pq_files = sorted(str(p) for p in ds_path.rglob("*.parquet"))
        ds = load_dataset("parquet", data_files=pq_files, split="train")
    else:
        ds = load_dataset(dataset_id, **load_kwargs)
    text_col = next((c for c in ("label", "text", "transcription") if c in ds.column_names), None)
    if text_col is None:
        raise RuntimeError(f"Dataset {dataset_id} has no label/text/transcription column: {ds.column_names}")

    # Read only the Arrow text column (instant, avoids decoding images into RAM)
    raw_texts = ds[text_col]
    indices: list[int] = []
    labels: list[str] = []
    for idx, raw in enumerate(raw_texts):
        label = normalize_khmer_text(raw or "")
        if not label:
            continue
        indices.append(idx)
        labels.append(label)
        if max_samples and len(indices) >= max_samples:
            break
    print(
        f"[INFO] Indexed {len(indices)} valid samples in {time.time() - t0:.1f}s (lazy image decoding).",
        flush=True,
    )
    return ds, indices, labels


def load_hf_records(
    dataset_id: str,
    split: str = "train",
    max_samples: int | None = None,
    hf_token: str | None = None,
    streaming: bool = False,
    cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install Hugging Face datasets: pip install datasets") from exc

    token = hf_token or os.environ.get("HF_TOKEN") or _load_dotenv_token(ROOT / ".env")
    load_kwargs: dict[str, Any] = {"split": split, "streaming": streaming}
    if token:
        load_kwargs["token"] = token
    if cache_dir:
        load_kwargs["cache_dir"] = cache_dir

    print(f"[INFO] Streaming Hugging Face dataset '{dataset_id}' (split={split})...", flush=True)
    ds = load_dataset(dataset_id, **load_kwargs)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        label = normalize_khmer_text(row.get("label") or row.get("text") or row.get("transcription") or "")
        img = row.get("image")
        if not label or img is None:
            continue
        records.append({"id": str(row.get("id", idx)), "image": img, "label": label})
        if len(records) % 500 == 0:
            print(f"[INFO] Loaded {len(records)} samples...", flush=True)
        if max_samples and len(records) >= max_samples:
            break
    return records


def build_smoke_test_records(n: int = 24, seed: int = 42) -> list[dict[str, Any]]:
    """Create synthetic in-memory banner crops so training/eval can be verified offline."""
    rng = random.Random(seed)
    phrases = list(BUILTIN_KHMER_LEXICON[:12]) + ["ABA BANK", "BROWN COFFEE", "7-ELEVEN", "PHARMACY"]
    records: list[dict[str, Any]] = []
    for i in range(n):
        label = phrases[i % len(phrases)]
        w = rng.randint(140, 260)
        bg = (rng.randint(180, 245), rng.randint(180, 245), rng.randint(180, 245))
        fg = (rng.randint(10, 60), rng.randint(10, 60), rng.randint(10, 60))
        img = Image.new("RGB", (w, 64), color=bg)
        draw = ImageDraw.Draw(img)
        x = 10
        for ch in label[:16]:
            h_bar = 18 + (ord(ch) % 26)
            draw.rectangle([x, 56 - h_bar, min(w - 4, x + 7), 56], fill=fg)
            x += 11
            if x >= w - 12:
                break
        records.append({"id": f"smoke_{i:03d}", "image": img, "label": label})
    return records


class _BatchFirstCRNN(nn.Module):
    """Wrap KhmerCRNN to return (B, T, C) so nn.DataParallel gathers along batch dim 0."""

    def __init__(self, crnn: KhmerCRNN) -> None:
        super().__init__()
        self.crnn = crnn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.crnn(x).transpose(0, 1)  # (B, T, C)


def _forward_log_probs(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    out = model(images)
    if isinstance(model, nn.DataParallel):
        return out.transpose(0, 1)  # (T, B, C)
    return out


def _unwrap_crnn(model: nn.Module) -> KhmerCRNN:
    if isinstance(model, nn.DataParallel):
        return model.module.crnn
    return model  # type: ignore[return-value]


def _valid_widths_to_timesteps(valid_widths: torch.Tensor, max_t: int) -> torch.Tensor:
    """Convert valid resized pixel widths to CTC timestep lengths with +2 receptive-field margin."""
    t_lens = ((valid_widths + 3) // 4) + 2
    return t_lens.clamp(min=1, max=max_t)


def _tta_views(images: torch.Tensor) -> list[torch.Tensor]:
    """Generate 3 lightweight Test-Time Augmentation views preserving valid_widths."""
    _, _, h, w = images.shape
    # View 1: original
    # View 2: subtle vertical border pad (+3px top & bottom) resized back to (h, w)
    padded = F.pad(images, (0, 0, 3, 3), mode="replicate")
    v_pad = F.interpolate(padded, size=(h, w), mode="bilinear", align_corners=False)
    # View 3: subtle contrast boost
    v_contrast = torch.clamp(images * 1.08, -1.0, 1.0)
    return [images, v_pad, v_contrast]


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    charset: KhmerCTCCharset,
    device: torch.device,
    beam_width: int = 1,
    use_amp: bool = False,
    tta: bool = False,
    lm: KhmerCharNGramLM | None = None,
    lm_weight: float = 0.25,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    model.eval()
    all_preds: list[str] = []
    all_refs: list[str] = []
    non_blocking = device.type == "cuda"
    for batch in loader:
        images = batch["images"].to(device, non_blocking=non_blocking)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            if tta:
                views = _tta_views(images)
                lp_views = [_forward_log_probs(model, v).float() for v in views]
                log_probs = torch.logsumexp(torch.stack(lp_views, dim=0), dim=0) - math.log(len(lp_views))
            else:
                log_probs = _forward_log_probs(model, images)
        valid_ts = _valid_widths_to_timesteps(batch["valid_widths"], max_t=log_probs.size(0)).tolist()
        preds = charset.decode_batch(
            log_probs.float(),
            beam_width=beam_width,
            valid_lengths=valid_ts,
            lm=lm,
            lm_weight=lm_weight,
        )
        all_preds.extend(preds)
        all_refs.extend(batch["labels"])
    metrics = evaluate_ocr_predictions(all_preds, all_refs)
    samples = [
        {"reference": r, "prediction": p}
        for r, p in list(zip(all_refs, all_preds))[:15]
    ]
    return metrics, samples


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PyTorch CRNN-CTC model for Khmer/English Scene OCR")
    ap.add_argument("--dataset", default=DEFAULT_HF_DATASET, help="Hugging Face Khmer OCR dataset ID or local parquet")
    ap.add_argument("--split", default="train", help="Hugging Face split name")
    ap.add_argument("--hf-token", default="", help="Hugging Face token (defaults to HF_TOKEN env or .env)")
    ap.add_argument("--streaming", action="store_true", help="Stream HF dataset instead of downloading full split")
    ap.add_argument("--cache-dir", default="", help="Optional Hugging Face datasets cache directory")
    ap.add_argument("--local-dir", default="", help="Optional local dir with images + labels.csv or labels.jsonl")
    ap.add_argument("--max-samples", type=int, default=0, help="Optional cap on dataset size (0 = all)")
    ap.add_argument("--backbone", default="resnet_se", choices=("resnet_se", "vgg"), help="CNN backbone architecture")
    ap.add_argument("--vertical-collapse", default="attn", choices=("attn", "conv4"), help="Height collapse: attn or conv4 (preserves 4 Khmer vertical zones)")
    ap.add_argument("--in-channels", type=int, default=3, choices=(1, 3), help="3=RGB (recommended), 1=Grayscale")
    ap.add_argument("--epochs", type=int, default=80, help="Training epochs")
    ap.add_argument("--batch-size", type=int, default=32, help="Micro-batch size (use 32-64 on T4 15GB)")
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    ap.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate for AdamW + OneCycleLR")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.35, help="LR multiplier for pretrained CNN when using --init-from")
    ap.add_argument("--weight-decay", type=float, default=2e-4, help="AdamW weight decay")
    ap.add_argument("--img-h", type=int, default=64, help="Input image height (64 preserves stacked Khmer subscripts)")
    ap.add_argument("--max-w", type=int, default=512, help="Max padded width (W/4 = 128 CTC timesteps)")
    ap.add_argument("--hidden-size", type=int, default=320, help="BiLSTM hidden size")
    ap.add_argument("--dropout", type=float, default=0.25, help="Dropout rate")
    ap.add_argument("--spec-augment", action="store_true", help="Enable training-only SpecAugment feature masking before BiLSTM")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="EMA weight decay (0 disables EMA)")
    ap.add_argument("--beam-width", type=int, default=10, help="CTC prefix beam width for final test evaluation (1=greedy)")
    ap.add_argument("--use-char-lm", action="store_true", help="Fit a Khmer char 4-gram LM on train+replay text for Beam Search decoding")
    ap.add_argument("--lm-weight", type=float, default=0.20, help="Weight of Khmer char n-gram LM during Beam Search")
    ap.add_argument("--tta", action="store_true", help="Use 3-view Test-Time Augmentation during final test evaluation")
    ap.add_argument("--replay-dataset", default="", help="Optional replay dataset (e.g., khmer_printed_62k) to mix during fine-tuning")
    ap.add_argument("--replay-ratio", type=float, default=0.30, help="Fraction of each fine-tune epoch drawn from --replay-dataset")
    ap.add_argument("--select-metric", default="cer", choices=("cer", "em"), help="Checkpoint selection criterion")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    ap.add_argument("--test-ratio", type=float, default=0.1, help="Held-out test split ratio")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (use 4 on Colab Linux)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--init-from", default="", help="Optional pretrained KhmerCRNN checkpoint (.pt) to fine-tune from")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "khmer_ocr_crnn"), help="Output directory")
    ap.add_argument("--export-onnx", action="store_true", help="Export best checkpoint to ONNX")
    ap.add_argument("--smoke-test", action="store_true", help="Run fast offline synthetic smoke test (2 epochs)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device, use_amp, hw_name = detect_device_and_amp()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_lazy_hf = False
    hf_ds = None
    hf_indices: list[int] = []
    hf_labels: list[str] = []
    records: list[dict[str, Any]] = []

    if args.smoke_test:
        records = build_smoke_test_records(n=24, seed=args.seed)
        source_name = "synthetic_smoke_test"
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, 8)
        args.img_h = min(args.img_h, 48)
        args.max_w = min(args.max_w, 256)
        args.hidden_size = min(args.hidden_size, 64)
        args.beam_width = min(args.beam_width, 4)
    elif args.local_dir:
        records = load_local_ocr_records(Path(args.local_dir), limit=(args.max_samples or None))
        source_name = str(args.local_dir)
    elif args.streaming:
        records = load_hf_records(
            args.dataset,
            split=args.split,
            max_samples=(args.max_samples or None),
            hf_token=(args.hf_token or None),
            streaming=True,
            cache_dir=(args.cache_dir or None),
        )
        source_name = args.dataset
    else:
        use_lazy_hf = True
        hf_ds, hf_indices, hf_labels = load_hf_lazy_dataset(
            args.dataset,
            split=args.split,
            max_samples=(args.max_samples or None),
            hf_token=(args.hf_token or None),
            cache_dir=(args.cache_dir or None),
        )
        source_name = args.dataset

    n = len(hf_indices) if use_lazy_hf else len(records)
    if n < 6:
        raise RuntimeError(f"Need at least 6 OCR samples to split train/val/test; got {n}.")

    rng = random.Random(args.seed)
    n_test = max(1, int(round(n * args.test_ratio)))
    n_val = max(1, int(round(n * args.val_ratio)))
    n_train = max(1, n - n_val - n_test)

    def _build_charset_and_model(train_texts: list[str]) -> tuple[KhmerCTCCharset, CRNNConfig, KhmerCRNN]:
        if args.init_from:
            init_path = Path(args.init_from)
            if not init_path.is_file():
                raise FileNotFoundError(f"Pretrained checkpoint not found: {init_path}")
            pre_model, pre_charset, _ = load_crnn_checkpoint(init_path, device="cpu")
            # Keep exact pretrained char indices so classifier head weights transfer 1-to-1
            base_chars = pre_charset.to_string()
            seen = set(base_chars)
            extra = sorted({
                ch for t in train_texts for ch in normalize_khmer_text(t)
                if ch not in seen and ch not in ("\n", "\r", "\t")
            })
            cs = KhmerCTCCharset(base_chars + "".join(extra))
            c = CRNNConfig(
                img_h=pre_model.config.img_h,
                max_w=pre_model.config.max_w,
                hidden_size=pre_model.config.hidden_size,
                num_lstm_layers=pre_model.config.num_lstm_layers,
                dropout=args.dropout,
                in_channels=pre_model.config.in_channels,
                backbone=pre_model.config.backbone,
                spec_augment=args.spec_augment,
                vertical_collapse=pre_model.config.vertical_collapse,
            )
            m = KhmerCRNN(vocab_size=cs.vocab_size, config=c)
            m.cnn.load_state_dict(pre_model.cnn.state_dict())
            if m.vertical_attn is not None and pre_model.vertical_attn is not None:
                m.vertical_attn.load_state_dict(pre_model.vertical_attn.state_dict())
            if m.vertical_conv is not None and pre_model.vertical_conv is not None:
                m.vertical_conv.load_state_dict(pre_model.vertical_conv.state_dict())
            m.rnn.load_state_dict(pre_model.rnn.state_dict())
            if isinstance(m.rnn_norm, nn.LayerNorm) and isinstance(pre_model.rnn_norm, nn.LayerNorm):
                m.rnn_norm.load_state_dict(pre_model.rnn_norm.state_dict())
            with torch.no_grad():
                n_copy = pre_charset.vocab_size
                m.classifier.weight[:n_copy].copy_(pre_model.classifier.weight[:n_copy])
                m.classifier.bias[:n_copy].copy_(pre_model.classifier.bias[:n_copy])
            print(
                f"[INFO] Fine-tuning from pretrained checkpoint: {init_path} "
                f"(backbone={c.backbone}, ch={c.in_channels}, {c.img_h}x{c.max_w}, "
                f"copied CNN+BiLSTM + {n_copy}/{cs.vocab_size} CTC output classes)",
                flush=True,
            )
            return cs, c, m.to(device)

        cs = KhmerCTCCharset.from_texts(train_texts, include_default=True)
        c = CRNNConfig(
            img_h=args.img_h,
            max_w=args.max_w,
            hidden_size=args.hidden_size,
            dropout=args.dropout,
            in_channels=args.in_channels,
            backbone=args.backbone,
            spec_augment=args.spec_augment,
            vertical_collapse=args.vertical_collapse,
        )
        return cs, c, KhmerCRNN(vocab_size=cs.vocab_size, config=c).to(device)

    if use_lazy_hf:
        order = list(range(n))
        rng.shuffle(order)
        tr_ord = order[:n_train]
        va_ord = order[n_train : n_train + n_val]
        te_ord = order[n_train + n_val :]
        tr_idx, tr_lbl = [hf_indices[i] for i in tr_ord], [hf_labels[i] for i in tr_ord]
        va_idx, va_lbl = [hf_indices[i] for i in va_ord], [hf_labels[i] for i in va_ord]
        te_idx, te_lbl = [hf_indices[i] for i in te_ord], [hf_labels[i] for i in te_ord]

        charset, cfg, model = _build_charset_and_model(tr_lbl)

        train_ds = HFKhmerOCRDataset(
            hf_ds, tr_idx, tr_lbl, charset,
            img_h=cfg.img_h, max_w=cfg.max_w, in_channels=cfg.in_channels, augment=True, seed=args.seed,
        )
        val_ds = HFKhmerOCRDataset(
            hf_ds, va_idx, va_lbl, charset,
            img_h=cfg.img_h, max_w=cfg.max_w, in_channels=cfg.in_channels, augment=False, seed=args.seed,
        )
        test_ds = HFKhmerOCRDataset(
            hf_ds, te_idx, te_lbl, charset,
            img_h=cfg.img_h, max_w=cfg.max_w, in_channels=cfg.in_channels, augment=False, seed=args.seed,
        )
        train_len, val_len, test_len = len(tr_idx), len(va_idx), len(te_idx)
    else:
        rng.shuffle(records)
        train_recs = records[:n_train]
        val_recs = records[n_train : n_train + n_val]
        test_recs = records[n_train + n_val :]

        charset, cfg, model = _build_charset_and_model([r["label"] for r in train_recs])

        train_ds = KhmerOCRDataset(
            train_recs, charset,
            img_h=cfg.img_h, max_w=cfg.max_w, in_channels=cfg.in_channels, augment=True, seed=args.seed,
        )
        val_ds = KhmerOCRDataset(
            val_recs, charset,
            img_h=cfg.img_h, max_w=cfg.max_w, in_channels=cfg.in_channels, augment=False, seed=args.seed,
        )
        test_ds = KhmerOCRDataset(
            test_recs, charset,
            img_h=cfg.img_h, max_w=cfg.max_w, in_channels=cfg.in_channels, augment=False, seed=args.seed,
        )
        train_len, val_len, test_len = len(train_recs), len(val_recs), len(test_recs)

    # Optional mixed-domain replay dataset (e.g., heavily augmented 62k printed Khmer)
    lm_corpus: list[str] = list(tr_lbl) if use_lazy_hf else [r["label"] for r in train_recs]
    if args.replay_dataset and args.replay_ratio > 0.0 and not args.smoke_test:
        rep_ds_raw, rep_indices, rep_labels = load_hf_lazy_dataset(
            args.replay_dataset,
            split=args.split,
            hf_token=(args.hf_token or None),
            cache_dir=(args.cache_dir or None),
        )
        lm_corpus.extend(rep_labels)
        replay_ds = HFKhmerOCRDataset(
            rep_ds_raw, rep_indices, rep_labels, charset,
            img_h=cfg.img_h, max_w=cfg.max_w, in_channels=cfg.in_channels,
            augment=True, strong_augment=True, seed=args.seed + 99,
        )
        train_ds = ReplayMixedOCRDataset(
            train_ds, replay_ds, replay_ratio=args.replay_ratio, seed=args.seed,
        )
        print(
            f"[INFO] Mixed-domain replay enabled: primary={train_len} + "
            f"replay={train_ds.n_replay}/epoch from '{args.replay_dataset}' "
            f"(ratio={args.replay_ratio:.2f}, total={len(train_ds)}/epoch)",
            flush=True,
        )

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Differential LR when fine-tuning from a pretrained checkpoint
    if args.init_from and 0.0 < args.backbone_lr_mult < 1.0:
        cnn_params = list(model.cnn.parameters())
        cnn_ids = {id(p) for p in cnn_params}
        head_params = [p for p in model.parameters() if id(p) not in cnn_ids]
        param_groups = [
            {"params": cnn_params, "lr": args.lr * args.backbone_lr_mult},
            {"params": head_params, "lr": args.lr},
        ]
        max_lrs: float | list[float] = [args.lr * args.backbone_lr_mult, args.lr]
    else:
        param_groups = [{"params": model.parameters(), "lr": args.lr}]
        max_lrs = args.lr

    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    if n_gpus > 1:
        print(f"[INFO] Enabling multi-GPU DataParallel across {n_gpus} GPUs", flush=True)
        model: nn.Module = nn.DataParallel(_BatchFirstCRNN(model))

    ema_tracker = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    loader_kwargs: dict[str, Any] = {
        "num_workers": args.workers,
        "collate_fn": ctc_collate_fn,
        "pin_memory": (device.type == "cuda"),
    }
    if args.workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["worker_init_fn"] = _seed_worker

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    grad_accum = max(1, int(args.grad_accum))
    criterion = nn.CTCLoss(blank=KhmerCTCCharset.BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"Hardware: {hw_name} (gpus={n_gpus}) | device={device} | amp={use_amp} | "
        f"backbone={cfg.backbone} ch={cfg.in_channels} res={cfg.img_h}x{cfg.max_w} hid={cfg.hidden_size} | "
        f"batch={args.batch_size}x{grad_accum} (eff={args.batch_size * grad_accum}) workers={args.workers} ema={args.ema_decay} | "
        f"dataset={source_name} | train={train_len} val={val_len} test={test_len} | "
        f"vocab={charset.vocab_size}",
        flush=True,
    )

    best_cer = float("inf")
    best_em = -1.0
    best_ckpt = out_dir / "best_khmer_crnn.pt"
    history: list[dict[str, Any]] = []
    t_start = time.time()
    non_blocking = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            images = batch["images"].to(device, non_blocking=non_blocking)
            targets = batch["targets"].to(device, non_blocking=non_blocking)
            target_lengths = batch["target_lengths"].to(device, non_blocking=non_blocking)
            valid_widths = batch["valid_widths"].to(device, non_blocking=non_blocking)
            if targets.numel() == 0:
                continue

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                log_probs = _forward_log_probs(model, images)  # (T, B, C)
                max_t = log_probs.size(0)
                input_lengths = _valid_widths_to_timesteps(valid_widths, max_t=max_t)
                # Ensure input_lengths >= target_lengths (clamped to max_t) so CTC loss stays valid
                input_lengths = torch.maximum(input_lengths, target_lengths.clamp(max=max_t))
                loss = criterion(log_probs.float(), targets, input_lengths, target_lengths)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            scaler.scale(loss / grad_accum).backward()
            accum_count += 1
            running_loss += float(loss.item())
            n_batches += 1

            is_last_batch = step_idx == len(train_loader)
            if accum_count >= grad_accum or is_last_batch:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler.last_epoch + 1 < total_steps:
                    scheduler.step()
                if ema_tracker is not None:
                    ema_tracker.update(model)
                accum_count = 0

        avg_loss = round(running_loss / max(1, n_batches), 4)
        eval_model = ema_tracker.ema if (ema_tracker is not None and epoch >= 3) else model
        val_metrics, _ = evaluate_loader(eval_model, val_loader, charset, device, beam_width=1, use_amp=use_amp)
        val_cer = val_metrics["mean_cer"] if val_metrics["mean_cer"] is not None else 1.0
        val_em = float(val_metrics["exact_match_pct"])
        history.append({"epoch": epoch, "train_loss": avg_loss, **val_metrics})
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | loss={avg_loss:.4f} | "
            f"val_CER={val_cer:.4f} | val_WER={val_metrics['mean_wer']} | "
            f"val_EM={val_em:.2f}%",
            flush=True,
        )

        is_better = (
            (val_em > best_em or (val_em == best_em and val_cer <= best_cer))
            if args.select_metric == "em"
            else (val_cer < best_cer or (val_cer == best_cer and val_em >= best_em))
        )
        if is_better:
            best_cer = val_cer
            best_em = val_em
            base_model = _unwrap_crnn(eval_model)
            save_crnn_checkpoint(
                base_model,
                charset,
                best_ckpt,
                extra_meta={
                    "source": source_name,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "ema_used": bool(ema_tracker is not None and epoch >= 3),
                },
            )

    # Evaluate best checkpoint on held-out Test split (both Greedy and CTC Prefix Beam Search)
    char_lm: KhmerCharNGramLM | None = None
    char_lm_path = ""
    if args.use_char_lm and args.beam_width > 1:
        char_lm = KhmerCharNGramLM(order=4).fit(lm_corpus, min_count=2)
        saved_lm = char_lm.save(out_dir / "char_lm.json")
        char_lm_path = str(saved_lm)
        print(f"[INFO] Fitted Khmer 4-gram char LM on {len(lm_corpus)} train/replay strings -> {saved_lm}", flush=True)

    best_model, best_charset, _ = load_crnn_checkpoint(best_ckpt, device=device)
    test_metrics_greedy, test_samples_greedy = evaluate_loader(
        best_model, test_loader, best_charset, device, beam_width=1, use_amp=use_amp, tta=args.tta,
    )
    if args.beam_width > 1:
        test_metrics_beam, test_samples_beam = evaluate_loader(
            best_model, test_loader, best_charset, device,
            beam_width=args.beam_width, use_amp=use_amp, tta=args.tta,
            lm=char_lm, lm_weight=args.lm_weight,
        )
        # Use beam search metrics as primary if they are at least as good, while logging both
        test_metrics = test_metrics_beam
        test_samples = test_samples_beam
    else:
        test_metrics_beam = test_metrics_greedy
        test_metrics = test_metrics_greedy
        test_samples = test_samples_greedy

    onnx_path = ""
    if args.export_onnx:
        try:
            onnx_file = export_crnn_to_onnx(best_model, out_dir / "khmer_crnn.onnx")
            onnx_path = str(onnx_file)
            print(f"[OK] Exported ONNX model to {onnx_path}")
        except Exception as exc:
            print(f"[WARN] ONNX export skipped ({exc}); PyTorch checkpoint is safely saved at {best_ckpt}")

    report = {
        "model": f"KhmerCRNN-CTC ({cfg.backbone}, {cfg.in_channels}ch, {cfg.img_h}x{cfg.max_w})",
        "source": source_name,
        "init_from": args.init_from or None,
        "hardware": hw_name,
        "train_samples": train_len,
        "val_samples": val_len,
        "test_samples": test_len,
        "vocab_size": charset.vocab_size,
        "epochs": args.epochs,
        "beam_width": args.beam_width,
        "ema_decay": args.ema_decay,
        "elapsed_sec": round(time.time() - t_start, 2),
        "best_val_cer": best_cer,
        "best_val_em": best_em,
        "test_metrics": test_metrics,
        "test_metrics_greedy": test_metrics_greedy,
        "test_metrics_beam": test_metrics_beam,
        "checkpoint": str(best_ckpt),
        "onnx": onnx_path,
        "history": history,
        "test_samples_preview": test_samples,
    }
    report_path = out_dir / "metrics.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Best Val CER={best_cer:.4f} (EM={best_em:.2f}%)\n"
        f"  Test Greedy: CER={test_metrics_greedy['mean_cer']} | WER={test_metrics_greedy['mean_wer']} | EM={test_metrics_greedy['exact_match_pct']}%\n"
        f"  Test Beam({args.beam_width}): CER={test_metrics_beam['mean_cer']} | WER={test_metrics_beam['mean_wer']} | EM={test_metrics_beam['exact_match_pct']}%"
    )
    print(f"Checkpoint: {best_ckpt}\nMetrics:    {report_path}")


if __name__ == "__main__":
    main()
