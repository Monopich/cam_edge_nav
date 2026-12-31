"""Trainable PyTorch CRNN (CNN + BiLSTM + CTC) Model for Khmer + English Scene OCR.

Replaces rule-based regex/lexicon lookup with a real end-to-end neural OCR model
designed for Cambodian street banners, shop signs, and Khmer stacked subscripts.

Key design choices for Khmer script:
  - Input height = 48 px (taller than standard 32 px Latin CRNNs to preserve
    stacked Khmer coeng subscripts and above/below dependent vowels).
  - Aspect-ratio-preserving resize + right padding (no horizontal squashing).
  - Asymmetric pooling (2x2 -> 2x2 -> 2x1 -> 2x1) preserves W/4 sequence length
    (e.g. 96 CTC timesteps for max_w=384) for long Khmer Unicode sequences.
  - Exports cleanly to PyTorch (.pt) and ONNX (.onnx) for edge deployment.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.khmer_ocr_dataset import compute_cer, levenshtein_distance, normalize_khmer_text

# Full Khmer Unicode block (U+1780..U+17FF) + standard ASCII letters, digits, punctuation
KHMER_UNICODE_CHARS = "".join(chr(cp) for cp in range(0x1780, 0x1800))
ASCII_OCR_CHARS = (
    " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "-.,:/()&+!?@#%$'\""
)
DEFAULT_CHARSET = KHMER_UNICODE_CHARS + ASCII_OCR_CHARS


def compute_wer(prediction: str, reference: str) -> float:
    """Compute Word Error Rate (WER) on whitespace-tokenized normalized text."""
    pred_words = normalize_khmer_text(prediction).split()
    ref_words = normalize_khmer_text(reference).split()
    if not ref_words:
        return 0.0 if not pred_words else 1.0
    # Word-level Levenshtein distance
    a, b = pred_words, ref_words
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        curr = [i]
        for j, wb in enumerate(b, 1):
            cost = 0 if wa == wb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return round(prev[-1] / float(len(ref_words)), 4)


class KhmerCharNGramLM:
    """Fast pure-Python character n-gram Language Model (Stupid Backoff) for CTC Beam Search.

    Zero external dependencies (no KenLM/pyctcdecode required). Trained on Khmer
    corpus labels (e.g., 62k printed + KhmerST train labels) to fix 1-2 character
    diacritic/consonant errors during CTC prefix beam search.
    """

    def __init__(self, order: int = 4, backoff: float = 0.4) -> None:
        self.order = max(2, int(order))
        self.backoff_log = math.log(max(1e-6, float(backoff)))
        self.log_probs: dict[str, float] = {}
        self.unk_log_prob: float = -10.0

    def fit(self, texts: Iterable[str], min_count: int = 2) -> "KhmerCharNGramLM":
        ngram_counts: list[Counter[str]] = [Counter() for _ in range(self.order)]
        total_chars = 0
        for raw in texts:
            s = normalize_khmer_text(raw)
            if not s:
                continue
            padded = ("^" * (self.order - 1)) + s + "$"
            total_chars += len(s) + 1
            for i in range(self.order - 1, len(padded)):
                for n in range(1, self.order + 1):
                    ngram_counts[n - 1][padded[i - n + 1 : i + 1]] += 1

        self.log_probs.clear()
        vocab_unigrams = max(1, len(ngram_counts[0]))
        denom_1 = float(total_chars + vocab_unigrams)
        for ch, cnt in ngram_counts[0].items():
            self.log_probs[ch] = math.log((cnt + 1.0) / denom_1)
        self.unk_log_prob = math.log(1.0 / denom_1)

        # Higher-order n-grams: store P(c | ctx) only when count >= min_count to stay compact
        for n in range(2, self.order + 1):
            ctx_counts = ngram_counts[n - 2]
            for ng, cnt in ngram_counts[n - 1].items():
                if cnt < min_count:
                    continue
                ctx_cnt = ctx_counts.get(ng[:-1], 0)
                if ctx_cnt > 0:
                    self.log_probs[ng] = math.log(cnt / float(ctx_cnt))
        return self

    def score_char(self, context: str, ch: str) -> float:
        """Return Stupid-Backoff log P(ch | context)."""
        ctx = ("^" * (self.order - 1) + context)[-(self.order - 1) :]
        penalty = 0.0
        for k in range(self.order - 1, 0, -1):
            lp = self.log_probs.get(ctx[-k:] + ch)
            if lp is not None:
                return penalty + lp
            penalty += self.backoff_log
        return penalty + self.log_probs.get(ch, self.unk_log_prob)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "order": self.order,
            "backoff_log": self.backoff_log,
            "unk_log_prob": self.unk_log_prob,
            "log_probs": self.log_probs,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "KhmerCharNGramLM":
        payload = json.loads(path.read_text(encoding="utf-8"))
        lm = cls(order=int(payload.get("order", 4)))
        lm.backoff_log = float(payload.get("backoff_log", math.log(0.4)))
        lm.unk_log_prob = float(payload.get("unk_log_prob", -10.0))
        lm.log_probs = {str(k): float(v) for k, v in (payload.get("log_probs") or {}).items()}
        return lm


class KhmerCTCCharset:
    """Character vocabulary for CTC decoding (index 0 is always CTC blank)."""

    BLANK_IDX = 0

    def __init__(self, chars: str = DEFAULT_CHARSET) -> None:
        seen: set[str] = set()
        unique_chars: list[str] = []
        for ch in chars:
            if ch not in seen and ch not in ("\n", "\r", "\t"):
                seen.add(ch)
                unique_chars.append(ch)
        self.chars: list[str] = unique_chars
        self.char_to_idx: dict[str, int] = {ch: idx + 1 for idx, ch in enumerate(self.chars)}
        self.idx_to_char: dict[int, str] = {idx + 1: ch for idx, ch in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars) + 1  # +1 for CTC blank at 0

    @classmethod
    def from_texts(cls, texts: Iterable[str], include_default: bool = True) -> "KhmerCTCCharset":
        extra: list[str] = []
        base = DEFAULT_CHARSET if include_default else ""
        seen = set(base)
        for t in texts:
            for ch in normalize_khmer_text(t):
                if ch not in seen and ch not in ("\n", "\r", "\t"):
                    seen.add(ch)
                    extra.append(ch)
        return cls(base + "".join(sorted(extra)))

    def encode(self, text: str) -> list[int]:
        norm = normalize_khmer_text(text)
        return [self.char_to_idx[ch] for ch in norm if ch in self.char_to_idx]

    def decode_greedy(self, indices: Iterable[int]) -> str:
        """Collapse repeated CTC tokens and remove blank (0)."""
        out: list[str] = []
        prev = self.BLANK_IDX
        for raw_idx in indices:
            idx = int(raw_idx)
            if idx != self.BLANK_IDX and idx != prev:
                ch = self.idx_to_char.get(idx)
                if ch is not None:
                    out.append(ch)
            prev = idx
        return normalize_khmer_text("".join(out))

    def decode_beam_search(
        self,
        log_probs_seq: np.ndarray | torch.Tensor,
        beam_width: int = 10,
        top_k: int = 15,
        lm: KhmerCharNGramLM | None = None,
        lm_weight: float = 0.25,
    ) -> str:
        """Pure-Python CTC Prefix Beam Search with optional Khmer Char n-gram LM rescoring.

        Aggregates probability mass over equivalent CTC alignments (e.g. repeated
        tokens and blank placements) and optionally scores new character extensions
        with a lightweight Khmer character n-gram language model.
        """
        if isinstance(log_probs_seq, torch.Tensor):
            lp = log_probs_seq.detach().cpu().numpy()
        else:
            lp = np.asarray(log_probs_seq, dtype=np.float32)

        if lp.ndim != 2 or lp.shape[0] == 0:
            return ""
        if beam_width <= 1:
            return self.decode_greedy(lp.argmax(axis=-1).tolist())

        neg_inf = float("-inf")
        use_lm = lm is not None and lm_weight > 0.0
        lm_ctx_len = (lm.order - 1) if lm is not None else 0

        def _log_add(a: float, b: float) -> float:
            if a == neg_inf:
                return b
            if b == neg_inf:
                return a
            if a > b:
                return a + float(np.log1p(np.exp(b - a)))
            return b + float(np.log1p(np.exp(a - b)))

        def _lm_bonus(prefix: tuple[int, ...], c_idx: int) -> float:
            if not use_lm:
                return 0.0
            ch = self.idx_to_char.get(c_idx)
            if ch is None:
                return 0.0
            ctx = "".join(self.idx_to_char.get(i, "") for i in prefix[-lm_ctx_len:])
            return lm_weight * lm.score_char(ctx, ch)  # type: ignore[union-attr]

        # Map prefix tuple -> (log_prob_ending_blank, log_prob_ending_non_blank)
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
        vocab_size = lp.shape[1]
        k = min(max(top_k, beam_width + 2), vocab_size)

        for t in range(lp.shape[0]):
            frame = lp[t]
            # Always keep blank + top-k highest-probability symbols for speed
            top_indices = np.argpartition(frame, -k)[-k:]
            cand_set = set(int(i) for i in top_indices)
            cand_set.add(self.BLANK_IDX)

            next_beams: dict[tuple[int, ...], list[float]] = {}

            for prefix, (p_b, p_nb) in beams.items():
                p_total = _log_add(p_b, p_nb)
                last_sym = prefix[-1] if prefix else None

                for c in cand_set:
                    p_c = float(frame[c])
                    if c == self.BLANK_IDX:
                        nb = next_beams.get(prefix)
                        if nb is None:
                            next_beams[prefix] = [p_total + p_c, neg_inf]
                        else:
                            nb[0] = _log_add(nb[0], p_total + p_c)
                    else:
                        if c == last_sym:
                            # Same char without intervening blank stays on same prefix
                            nb_same = next_beams.get(prefix)
                            if nb_same is None:
                                next_beams[prefix] = [neg_inf, p_nb + p_c]
                            else:
                                nb_same[1] = _log_add(nb_same[1], p_nb + p_c)
                            # Same char after blank extends prefix
                            if p_b != neg_inf:
                                new_prefix = prefix + (c,)
                                bonus = _lm_bonus(prefix, c)
                                nb_ext = next_beams.get(new_prefix)
                                if nb_ext is None:
                                    next_beams[new_prefix] = [neg_inf, p_b + p_c + bonus]
                                else:
                                    nb_ext[1] = _log_add(nb_ext[1], p_b + p_c + bonus)
                        else:
                            new_prefix = prefix + (c,)
                            bonus = _lm_bonus(prefix, c)
                            nb_ext = next_beams.get(new_prefix)
                            if nb_ext is None:
                                next_beams[new_prefix] = [neg_inf, p_total + p_c + bonus]
                            else:
                                nb_ext[1] = _log_add(nb_ext[1], p_total + p_c + bonus)

            # Prune to top beam_width prefixes by total log-probability
            ranked = sorted(
                next_beams.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]
            beams = {pref: (vals[0], vals[1]) for pref, vals in ranked}

        best_prefix = max(
            beams.items(),
            key=lambda kv: _log_add(kv[1][0], kv[1][1])
            + (
                lm_weight * lm.score_char("".join(self.idx_to_char.get(i, "") for i in kv[0][-lm_ctx_len:]), "$")
                if use_lm and kv[0]
                else 0.0
            ),
        )[0]
        out = [self.idx_to_char[idx] for idx in best_prefix if idx in self.idx_to_char]
        return normalize_khmer_text("".join(out))

    def decode_batch(
        self,
        log_probs: torch.Tensor,
        beam_width: int = 1,
        valid_lengths: Iterable[int] | None = None,
        lm: KhmerCharNGramLM | None = None,
        lm_weight: float = 0.25,
    ) -> list[str]:
        """Decode CTC log_probs of shape (T, B, C) via greedy or prefix beam search (+ optional LM)."""
        if beam_width <= 1:
            preds = log_probs.argmax(dim=-1).transpose(0, 1).detach().cpu().tolist()  # (B, T)
            if valid_lengths is not None:
                lengths = list(valid_lengths)
                return [self.decode_greedy(seq[: max(1, int(L))]) for seq, L in zip(preds, lengths)]
            return [self.decode_greedy(seq) for seq in preds]

        lp_np = log_probs.transpose(0, 1).detach().cpu().numpy()  # (B, T, C)
        if valid_lengths is not None:
            lengths = list(valid_lengths)
            return [
                self.decode_beam_search(
                    lp_np[i, : max(1, int(lengths[i]))],
                    beam_width=beam_width,
                    lm=lm,
                    lm_weight=lm_weight,
                )
                for i in range(lp_np.shape[0])
            ]
        return [
            self.decode_beam_search(lp_np[i], beam_width=beam_width, lm=lm, lm_weight=lm_weight)
            for i in range(lp_np.shape[0])
        ]

    def to_string(self) -> str:
        return "".join(self.chars)


def preprocess_ocr_image_with_length(
    img: Image.Image | np.ndarray,
    img_h: int = 64,
    max_w: int = 512,
    in_channels: int = 3,
) -> tuple[torch.Tensor, int]:
    """Convert PIL/NumPy image to normalized tensor (C, img_h, max_w) in [-1, 1] and return valid width.

    Preserves aspect ratio and right-pads with the border median so Khmer
    stacked subscripts are not distorted. Returning ``new_w`` lets CTC loss and
    decoding ignore padded trailing columns.
    """
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img)
    else:
        pil = img

    mode = "RGB" if int(in_channels) == 3 else "L"
    converted = pil.convert(mode)
    orig_w, orig_h = converted.size
    if orig_w <= 0 or orig_h <= 0:
        arr = np.zeros((int(in_channels), img_h, max_w), dtype=np.float32)
        return torch.from_numpy(arr), 8

    scale = img_h / float(orig_h)
    new_w = max(8, min(max_w, int(round(orig_w * scale))))
    resized = converted.resize((new_w, img_h), Image.Resampling.BICUBIC)
    arr_resized = np.asarray(resized, dtype=np.float32) / 255.0

    if int(in_channels) == 3:
        # arr_resized: (H, new_w, 3)
        pad_val = np.median(arr_resized[:, -1, :], axis=0) if arr_resized.size else np.full(3, 0.5, dtype=np.float32)
        canvas = np.empty((img_h, max_w, 3), dtype=np.float32)
        canvas[:] = pad_val
        canvas[:, :new_w, :] = arr_resized
        canvas = (canvas - 0.5) / 0.5  # [-1, 1]
        tensor = torch.from_numpy(canvas.transpose(2, 0, 1))  # (3, H, max_w)
    else:
        pad_val_l = float(np.median(arr_resized[:, -1])) if arr_resized.size else 0.5
        canvas_l = np.full((img_h, max_w), pad_val_l, dtype=np.float32)
        canvas_l[:, :new_w] = arr_resized
        canvas_l = (canvas_l - 0.5) / 0.5
        tensor = torch.from_numpy(canvas_l).unsqueeze(0)  # (1, H, max_w)

    return tensor, new_w


def preprocess_ocr_image(
    img: Image.Image | np.ndarray,
    img_h: int = 64,
    max_w: int = 512,
    in_channels: int = 3,
) -> torch.Tensor:
    """Convert PIL/NumPy image to normalized tensor (C, img_h, max_w) in [-1, 1]."""
    tensor, _ = preprocess_ocr_image_with_length(
        img,
        img_h=img_h,
        max_w=max_w,
        in_channels=in_channels,
    )
    return tensor


@dataclass
class CRNNConfig:
    img_h: int = 64
    max_w: int = 512
    hidden_size: int = 320
    num_lstm_layers: int = 2
    dropout: float = 0.25
    in_channels: int = 3
    backbone: str = "resnet_se"  # "resnet_se" (recommended) or "vgg" (legacy)
    spec_augment: bool = False  # Training-only time/channel feature masking (no extra params)
    vertical_collapse: str = "attn"  # "attn" (default/legacy) or "conv4" (preserves 4 Khmer vertical zones)


class _SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for cluttered outdoor signs."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w), inplace=True)))
        return x * w


class _ResSEBlock(nn.Module):
    """Residual block with BatchNorm, SiLU, and SE channel attention."""

    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = _SEBlock(out_ch) if use_se else nn.Identity()
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.shortcut(x), inplace=True)


class KhmerCRNN(nn.Module):
    """CNN (ResNet-SE or legacy VGG) + BiLSTM + CTC recognizer for Khmer/English street text."""

    def __init__(self, vocab_size: int, config: CRNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or CRNNConfig()
        self.vocab_size = int(vocab_size)
        in_ch = int(self.config.in_channels)

        if self.config.backbone == "vgg":
            self.cnn = nn.Sequential(
                # (B, C, 48, W) -> (B, 64, 24, W/2)
                nn.Conv2d(in_ch, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                # (B, 64, 24, W/2) -> (B, 128, 12, W/4)
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                # (B, 128, 12, W/4) -> (B, 256, 6, W/4)
                nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                # (B, 256, 6, W/4) -> (B, 512, 3, W/4)
                nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                # Collapse vertical dim 3 -> 1 while preserving W/4 sequence length
                nn.Conv2d(512, 512, kernel_size=(3, 1), stride=1, padding=0, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
            )
            self.vertical_attn: nn.Module | None = None
            self.vertical_conv: nn.Module | None = None
            self.feat_drop: nn.Module = nn.Identity()
            self.rnn_norm: nn.Module = nn.Identity()
            self.head_drop: nn.Module = nn.Identity()
        else:
            # ResNet-SE backbone: preserves W/4 sequence length and sharp Khmer vertical strokes
            self.cnn = nn.Sequential(
                # Stem: downsample first to save ~75% activation VRAM at 64x512
                nn.Conv2d(in_ch, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                _ResSEBlock(64, 64, use_se=False),
                # Stage 1: -> (B, 128, H/4, W/4)
                _ResSEBlock(64, 128, use_se=True),
                _ResSEBlock(128, 128, use_se=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                # Stage 2: -> (B, 256, H/8, W/4)
                _ResSEBlock(128, 256, use_se=True),
                _ResSEBlock(256, 256, use_se=True),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                # Stage 3: -> (B, 512, H/16, W/4)
                _ResSEBlock(256, 512, use_se=True),
                _ResSEBlock(512, 512, use_se=True),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                # Vertical context refinement before height collapse
                nn.Conv2d(512, 512, kernel_size=(3, 1), stride=1, padding=(1, 0), bias=False),
                nn.BatchNorm2d(512),
                nn.SiLU(inplace=True),
            )
            # Vertical collapse: "conv4" preserves the 4 Khmer vertical zones (above-vowel,
            # consonant, 1st coeng, 2nd coeng/below-vowel) instead of averaging height.
            if self.config.vertical_collapse == "conv4":
                self.vertical_conv = nn.Sequential(
                    nn.Conv2d(512, 512, kernel_size=(4, 1), stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(512),
                    nn.SiLU(inplace=True),
                )
                self.vertical_attn = None
            else:
                self.vertical_conv = None
                self.vertical_attn = nn.Conv2d(512, 1, kernel_size=1)
            self.feat_drop = nn.Dropout(p=self.config.dropout * 0.6)
            self.rnn_norm = nn.LayerNorm(self.config.hidden_size * 2)
            self.head_drop = nn.Dropout(p=self.config.dropout)

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_lstm_layers,
            bidirectional=True,
            dropout=self.config.dropout if self.config.num_lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(self.config.hidden_size * 2, self.vocab_size)

    def _apply_spec_augment(self, seq: torch.Tensor) -> torch.Tensor:
        """Training-only SpecAugment (time + channel masking) on (T, B, C) CNN features."""
        t_len, batch_size, channels = seq.shape
        if t_len < 8 or channels < 16:
            return seq
        out = seq.clone()
        max_t_mask = max(2, min(8, t_len // 16))
        max_c_mask = max(8, min(48, channels // 10))
        for b in range(batch_size):
            # 2 short random time masks
            for _ in range(2):
                tw = int(torch.randint(1, max_t_mask + 1, (1,), device=seq.device).item())
                t0 = int(torch.randint(0, max(1, t_len - tw + 1), (1,), device=seq.device).item())
                out[t0 : t0 + tw, b, :] = 0.0
            # 1 random channel mask
            cw = int(torch.randint(1, max_c_mask + 1, (1,), device=seq.device).item())
            c0 = int(torch.randint(0, max(1, channels - cw + 1), (1,), device=seq.device).item())
            out[:, b, c0 : c0 + cw] = 0.0
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return CTC log-probabilities of shape (T, B, vocab_size)."""
        feat = self.cnn(x)  # (B, 512, H', W')
        if self.vertical_conv is not None:
            if feat.size(2) != 4:
                feat = F.adaptive_avg_pool2d(feat, (4, feat.size(3)))
            feat = self.vertical_conv(feat).squeeze(2)  # (B, 512, W')
        elif self.vertical_attn is not None and feat.size(2) > 1:
            attn_w = F.softmax(self.vertical_attn(feat), dim=2)  # (B, 1, H', W')
            feat = (feat * attn_w).sum(dim=2)  # (B, 512, W')
        elif feat.size(2) != 1:
            feat = feat.mean(dim=2)
        else:
            feat = feat.squeeze(2)  # (B, 512, T)
        seq = feat.permute(2, 0, 1)  # (T, B, 512)
        if self.training and self.config.spec_augment:
            seq = self._apply_spec_augment(seq)
        seq = self.feat_drop(seq)
        rnn_out, _ = self.rnn(seq)  # (T, B, 2*hidden)
        rnn_out = self.head_drop(self.rnn_norm(rnn_out))
        logits = self.classifier(rnn_out)  # (T, B, vocab_size)
        return F.log_softmax(logits, dim=-1)


def save_crnn_checkpoint(
    model: KhmerCRNN,
    charset: KhmerCTCCharset,
    path: Path,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "charset": charset.to_string(),
        "config": {
            "img_h": model.config.img_h,
            "max_w": model.config.max_w,
            "hidden_size": model.config.hidden_size,
            "num_lstm_layers": model.config.num_lstm_layers,
            "dropout": model.config.dropout,
            "in_channels": model.config.in_channels,
            "backbone": model.config.backbone,
            "vertical_collapse": model.config.vertical_collapse,
        },
        "meta": extra_meta or {},
    }
    torch.save(payload, str(path))
    return path


def load_crnn_checkpoint(
    path: Path,
    device: str | torch.device = "cpu",
) -> tuple[KhmerCRNN, KhmerCTCCharset, dict[str, Any]]:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    charset = KhmerCTCCharset(ckpt["charset"])
    raw_cfg = dict(ckpt["config"])
    # Backwards compatibility with older checkpoints
    raw_cfg.setdefault("in_channels", 1)
    raw_cfg.setdefault("backbone", "vgg")
    raw_cfg.setdefault("spec_augment", False)
    raw_cfg.setdefault("vertical_collapse", "attn")
    cfg = CRNNConfig(**raw_cfg)
    model = KhmerCRNN(vocab_size=charset.vocab_size, config=cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, charset, ckpt.get("meta") or {}


def export_crnn_to_onnx(model: KhmerCRNN, out_path: Path) -> Path:
    """Export trained KhmerCRNN to ONNX for lightweight CPU/edge inference."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, model.config.in_channels, model.config.img_h, model.config.max_w)
    export_kwargs: dict[str, Any] = {
        "input_names": ["image"],
        "output_names": ["log_probs"],
        "dynamic_axes": {"image": {0: "batch"}, "log_probs": {1: "batch"}},
        "opset_version": 14,
    }
    try:
        # PyTorch 2.6+ defaults to dynamo=True which requires `onnxscript`; use legacy exporter if needed
        torch.onnx.export(model_cpu, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(out_path), **export_kwargs)
    return out_path


class KhmerOCRPredictor:
    """Inference wrapper for a trained KhmerCRNN checkpoint."""

    def __init__(self, checkpoint_path: Path, device: str | None = None, beam_width: int = 10) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.charset, self.meta = load_crnn_checkpoint(checkpoint_path, device=self.device)
        self.beam_width = int(beam_width)

    @torch.inference_mode()
    def predict(self, img: Image.Image | np.ndarray, beam_width: int | None = None) -> str:
        tensor, valid_w = preprocess_ocr_image_with_length(
            img,
            img_h=self.model.config.img_h,
            max_w=self.model.config.max_w,
            in_channels=self.model.config.in_channels,
        )
        log_probs = self.model(tensor.unsqueeze(0).to(self.device))
        valid_t = min(log_probs.size(0), max(1, (valid_w + 3) // 4 + 2))
        bw = self.beam_width if beam_width is None else int(beam_width)
        return self.charset.decode_batch(log_probs, beam_width=bw, valid_lengths=[valid_t])[0]

    @torch.inference_mode()
    def predict_batch(self, images: list[Image.Image | np.ndarray], beam_width: int | None = None) -> list[str]:
        if not images:
            return []
        tensors: list[torch.Tensor] = []
        valid_ws: list[int] = []
        for im in images:
            t, vw = preprocess_ocr_image_with_length(
                im,
                img_h=self.model.config.img_h,
                max_w=self.model.config.max_w,
                in_channels=self.model.config.in_channels,
            )
            tensors.append(t)
            valid_ws.append(vw)
        batch = torch.stack(tensors, dim=0).to(self.device)
        log_probs = self.model(batch)
        max_t = log_probs.size(0)
        valid_ts = [min(max_t, max(1, (vw + 3) // 4 + 2)) for vw in valid_ws]
        bw = self.beam_width if beam_width is None else int(beam_width)
        return self.charset.decode_batch(log_probs, beam_width=bw, valid_lengths=valid_ts)


def evaluate_ocr_predictions(predictions: list[str], references: list[str]) -> dict[str, Any]:
    """Compute standard OCR thesis metrics: Mean CER, Mean WER, and Exact Match %."""
    if not references:
        return {"samples": 0, "mean_cer": None, "mean_wer": None, "exact_match_pct": 0.0}
    cers: list[float] = []
    wers: list[float] = []
    exact = 0
    for pred, ref in zip(predictions, references):
        p = normalize_khmer_text(pred)
        r = normalize_khmer_text(ref)
        cers.append(compute_cer(p, r))
        wers.append(compute_wer(p, r))
        if p == r:
            exact += 1
    n = len(references)
    return {
        "samples": n,
        "mean_cer": round(sum(cers) / n, 4),
        "mean_wer": round(sum(wers) / n, 4),
        "exact_match_pct": round(100.0 * exact / n, 2),
    }
