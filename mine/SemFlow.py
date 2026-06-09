#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import datetime as dt
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from joblib import dump
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

try:
    from transformers import AutoConfig, AutoModel, AutoTokenizer
except Exception:  # pragma: no cover
    AutoConfig = None
    AutoModel = None
    AutoTokenizer = None

try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception:  # pragma: no cover
    LoraConfig = None
    TaskType = None
    get_peft_model = None


POI_NAMES = [
    "restaurants and catering services",
    "vehicle-related services",
    "tourist attractions and scenic spots",
    "public facilities",
    "companies and enterprises",
    "transportation facilities",
    "financial and insurance services",
    "science, education, and cultural services",
    "residential buildings and communities",
    "shopping and retail services",
    "daily life services",
    "leisure and entertainment services",
    "medical and healthcare services",
    "accommodation services",
]


# -------------------------
# Utility
# -------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_trainable_state_dict(model: nn.Module):
    """Return only trainable parameters to avoid saving the frozen LLM backbone.

    The previous full state_dict can be several GB for each run because it includes
    the frozen Llama weights. For these ESWA ablation experiments, saving LoRA +
    task-specific trainable layers is sufficient and avoids filling the disk.
    """
    trainable_keys = {name for name, param in model.named_parameters() if param.requires_grad}
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key in trainable_keys
    }


def infer_device(cuda_visible_devices: Optional[str] = None) -> torch.device:
    if cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def parse_bool(x: str) -> bool:
    return str(x).lower() in {"1", "true", "yes", "y"}


# -------------------------
# Time and POI text encoding
# -------------------------

def _safe_datetime_from_mmddhh(ts: float, base_year: int) -> Tuple[int, int, int, int]:
    """Return month, day, hour, weekday. Fallback to day % 7 if the date is invalid."""
    s = str(int(ts)).zfill(6)
    month = int(s[:2])
    day = int(s[2:4])
    hour = int(s[4:6])
    try:
        cur = dt.datetime(base_year, month, day, hour)
        weekday = cur.weekday()  # Monday=0, Sunday=6
    except Exception:
        weekday = day % 7
    return month, day, hour, weekday


def encode_time_steps(time_steps: Sequence[float], base_year: int = 2024) -> np.ndarray:
    """Encode MMDDHH timestamps into 10-dimensional cyclical features.

    Compared with the original code, this version tries to recover the true weekday
    from base_year + MMDDHH. If the date is invalid, it falls back to day % 7.
    """
    features: List[List[float]] = []
    for ts in time_steps:
        month, day, hour, weekday = _safe_datetime_from_mmddhh(ts, base_year)

        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)
        day_sin = np.sin(2 * np.pi * day / 31)
        day_cos = np.cos(2 * np.pi * day / 31)
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        weekday_sin = np.sin(2 * np.pi * weekday / 7)
        weekday_cos = np.cos(2 * np.pi * weekday / 7)
        is_weekend = 1.0 if weekday >= 5 else 0.0
        is_peak_hour = 1.0 if (7 <= hour <= 9) or (17 <= hour <= 19) else 0.0

        features.append([
            month_sin, month_cos,
            day_sin, day_cos,
            hour_sin, hour_cos,
            weekday_sin, weekday_cos,
            is_weekend, is_peak_hour,
        ])
    return np.asarray(features, dtype=np.float32)


def make_poi_names_for_variant(variant: str, poi_names: Sequence[str], seed: int) -> List[str]:
    if variant == "random_labels":
        rng = np.random.default_rng(seed)
        names = list(poi_names)
        rng.shuffle(names)
        return names
    if variant == "counts_only_text":
        return [f"category_{i:02d}" for i in range(len(poi_names))]
    return list(poi_names)


def poi_vector_to_text(poi_vector: np.ndarray, poi_names: Sequence[str], text_template: str = "semantic") -> str:
    values = np.maximum(poi_vector.astype(np.float32), 0.0)
    total = float(values.sum())

    if total < 1e-6:
        if text_template == "counts_only":
            return "grid has almost no point of interest records."
        return (
            "This urban grid has very limited point-of-interest information, "
            "suggesting a sparse urban functional profile."
        )

    top_idx = np.argsort(values)[::-1][:5]
    top_desc = []
    for idx in top_idx:
        count = float(values[idx])
        share = count / total
        top_desc.append(f"{poi_names[idx]}: {count:.2f} ({share:.1%})")

    if text_template == "compact":
        return f"Total POI intensity {total:.2f}. Dominant POIs: {', '.join(top_desc)}."

    return (
        "This text describes the semantic functional profile of an urban grid based on point-of-interest categories. "
        f"The total POI intensity is {total:.2f}. "
        f"The dominant categories are {', '.join(top_desc)}. "
        "These POI categories provide semantic cues about land-use pattern, human activity distribution, "
        "and possible traffic generation characteristics of this area."
    )


# -------------------------
# Dataset and tokenizer
# -------------------------

class FlowDataset(Dataset):
    def __init__(
        self,
        time_steps: np.ndarray,
        flow_data_norm: np.ndarray,
        flow_data_raw: np.ndarray,
        poi_norm: np.ndarray,
        poi_raw: np.ndarray,
        grid_ids: np.ndarray,
        poi_names_for_text: Sequence[str],
        sequence_length: int = 168,
        base_year: int = 2024,
        text_template: str = "semantic",
    ) -> None:
        self.time_steps = time_steps
        self.time_features = encode_time_steps(time_steps, base_year=base_year)
        self.flow_data_norm = flow_data_norm
        self.flow_data_raw = flow_data_raw
        self.poi_norm = poi_norm
        self.poi_raw = poi_raw
        self.grid_ids = grid_ids.astype(np.int64)
        self.sequence_length = sequence_length
        self.poi_names_for_text = list(poi_names_for_text)
        self.text_template = text_template
        self.poi_texts = [
            poi_vector_to_text(self.poi_raw[i], self.poi_names_for_text, text_template=text_template)
            for i in range(len(self.poi_raw))
        ]

    def __len__(self) -> int:
        return len(self.grid_ids)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "grid_id": torch.tensor(self.grid_ids[idx], dtype=torch.long),
            "time_features": torch.tensor(self.time_features, dtype=torch.float32),
            "poi_numeric": torch.tensor(self.poi_norm[idx], dtype=torch.float32),
            "poi_text": self.poi_texts[idx],
            "target_flow": torch.tensor(self.flow_data_norm[idx], dtype=torch.float32),
            "target_flow_raw": torch.tensor(self.flow_data_raw[idx], dtype=torch.float32),
        }


class SimpleTokenizer:
    """A tiny whitespace/regex tokenizer for the trainable text-transformer ablation.

    It mimics the HuggingFace tokenizer call interface used by collate_fn.
    """
    def __init__(self, vocab: Optional[Dict[str, int]] = None) -> None:
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.vocab = vocab or {"<pad>": 0, "<unk>": 1}

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return re.findall(r"[A-Za-z0-9_\.%-]+", text.lower())

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1, max_vocab_size: int = 8000) -> "SimpleTokenizer":
        counts: Dict[str, int] = {}
        for text in texts:
            for tok in cls.tokenize(text):
                counts[tok] = counts.get(tok, 0) + 1
        items = sorted([kv for kv in counts.items() if kv[1] >= min_freq], key=lambda kv: (-kv[1], kv[0]))
        vocab = {"<pad>": 0, "<unk>": 1}
        for tok, _ in items[: max(0, max_vocab_size - 2)]:
            vocab[tok] = len(vocab)
        return cls(vocab=vocab)

    def __call__(self, texts: Sequence[str], padding: bool = True, truncation: bool = True,
                 max_length: int = 128, return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        ids: List[List[int]] = []
        for text in texts:
            arr = [self.vocab.get(tok, self.unk_token_id) for tok in self.tokenize(text)]
            if truncation:
                arr = arr[:max_length]
            if not arr:
                arr = [self.unk_token_id]
            ids.append(arr)
        max_len = max(len(x) for x in ids) if padding else max_length
        max_len = min(max_len, max_length)
        out_ids = []
        masks = []
        for arr in ids:
            arr = arr[:max_len]
            pad_len = max_len - len(arr)
            out_ids.append(arr + [self.pad_token_id] * pad_len)
            masks.append([1] * len(arr) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(out_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class NullTokenizer(SimpleTokenizer):
    def __init__(self) -> None:
        super().__init__({"<pad>": 0, "<unk>": 1})

    def __call__(self, texts: Sequence[str], padding: bool = True, truncation: bool = True,
                 max_length: int = 128, return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        batch = len(texts)
        return {
            "input_ids": torch.zeros((batch, 1), dtype=torch.long),
            "attention_mask": torch.zeros((batch, 1), dtype=torch.long),
        }


def build_collate_fn(tokenizer, max_text_length: int = 128):
    def collate_fn(batch: Sequence[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        grid_id = torch.stack([item["grid_id"] for item in batch], dim=0)
        time_features = torch.stack([item["time_features"] for item in batch], dim=0)
        poi_numeric = torch.stack([item["poi_numeric"] for item in batch], dim=0)
        target_flow = torch.stack([item["target_flow"] for item in batch], dim=0)
        target_flow_raw = torch.stack([item["target_flow_raw"] for item in batch], dim=0)
        poi_texts = [str(item["poi_text"]) for item in batch]
        tokenized = tokenizer(
            poi_texts,
            padding=True,
            truncation=True,
            max_length=max_text_length,
            return_tensors="pt",
        )
        return {
            "grid_id": grid_id,
            "time_features": time_features,
            "poi_numeric": poi_numeric,
            "poi_input_ids": tokenized["input_ids"],
            "poi_attention_mask": tokenized["attention_mask"],
            "target_flow": target_flow,
            "target_flow_raw": target_flow_raw,
        }
    return collate_fn


# -------------------------
# Splits and data loading
# -------------------------

def infer_grid_shape(num_grids: int, rows: Optional[int], cols: Optional[int]) -> Tuple[int, int]:
    if rows and cols:
        return rows, cols
    if num_grids == 5000:
        return 50, 100
    r = int(math.sqrt(num_grids))
    while r > 1 and num_grids % r != 0:
        r -= 1
    c = int(math.ceil(num_grids / r))
    return r, c


def make_split(num_grids: int, seed: int, split_type: str = "random",
               train_ratio: float = 0.70, val_ratio: float = 0.15,
               grid_rows: Optional[int] = None, grid_cols: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.arange(num_grids)
    if split_type == "random":
        rng = np.random.default_rng(seed)
        rng.shuffle(ids)
        train_size = int(train_ratio * num_grids)
        val_size = int(val_ratio * num_grids)
        return ids[:train_size], ids[train_size:train_size + val_size], ids[train_size + val_size:]

    if split_type == "spatial_block":
        rows, cols = infer_grid_shape(num_grids, grid_rows, grid_cols)
        col_ids = ids % cols
        train_col_end = int(train_ratio * cols)
        val_col_end = int((train_ratio + val_ratio) * cols)
        train_ids = ids[col_ids < train_col_end]
        val_ids = ids[(col_ids >= train_col_end) & (col_ids < val_col_end)]
        test_ids = ids[col_ids >= val_col_end]
        if len(train_ids) == 0 or len(val_ids) == 0 or len(test_ids) == 0:
            raise ValueError("spatial_block split produced an empty split. Please set --grid_rows/--grid_cols.")
        return train_ids, val_ids, test_ids

    if split_type == "poi_cluster":
        raise ValueError("poi_cluster split is not implemented in this runner to avoid adding sklearn clustering dependencies to the training script.")

    raise ValueError(f"Unknown split_type: {split_type}")


@dataclass
class DataBundle:
    train_set: FlowDataset
    val_set: FlowDataset
    test_set: FlowDataset
    flow_scaler: StandardScaler
    poi_scaler: StandardScaler
    num_grids: int
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray
    time_steps: np.ndarray
    raw_flow: np.ndarray
    raw_poi: np.ndarray


def load_data(
    data_dir: str,
    flow_type: str,
    flow_file: Optional[str],
    variant: str,
    seed: int,
    sequence_length: int,
    split_type: str,
    train_ratio: float,
    val_ratio: float,
    poi_names: Sequence[str],
    base_year: int,
    grid_rows: Optional[int],
    grid_cols: Optional[int],
) -> DataBundle:
    if flow_file is None:
        flow_file = os.path.join(data_dir, f"{flow_type}.npy")
    poi_file = os.path.join(data_dir, "poi.npy")

    if not os.path.exists(flow_file):
        raise FileNotFoundError(f"Cannot find flow file: {flow_file}")
    if not os.path.exists(poi_file):
        raise FileNotFoundError(f"Cannot find POI file: {poi_file}")

    flow = np.load(flow_file, allow_pickle=True)
    poi = np.load(poi_file, allow_pickle=True)

    time_steps = flow[0].astype(np.float32)
    raw_flow = flow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)

    if len(time_steps) != sequence_length:
        raise ValueError(f"Expected sequence_length={sequence_length}, got {len(time_steps)}")
    if raw_poi.shape[0] != raw_flow.shape[0]:
        raise ValueError(f"POI grids {raw_poi.shape[0]} != flow grids {raw_flow.shape[0]}")
    if raw_poi.shape[1] != len(poi_names):
        raise ValueError(f"POI dim {raw_poi.shape[1]} != len(POI_NAMES) {len(poi_names)}")

    num_grids = raw_flow.shape[0]
    train_ids, val_ids, test_ids = make_split(
        num_grids=num_grids,
        seed=seed,
        split_type=split_type,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )

    flow_scaler = StandardScaler()
    flow_scaler.fit(raw_flow[train_ids].reshape(-1, 1))
    norm_flow = flow_scaler.transform(raw_flow.reshape(-1, 1)).reshape(raw_flow.shape).astype(np.float32)

    poi_scaler = StandardScaler()
    poi_scaler.fit(raw_poi[train_ids])
    norm_poi = poi_scaler.transform(raw_poi).astype(np.float32)

    poi_names_for_text = make_poi_names_for_variant(variant, poi_names, seed=seed)
    text_template = "compact" if variant == "counts_only_text" else "semantic"

    train_set = FlowDataset(time_steps, norm_flow[train_ids], raw_flow[train_ids], norm_poi[train_ids], raw_poi[train_ids],
                            train_ids, poi_names_for_text, sequence_length, base_year, text_template)
    val_set = FlowDataset(time_steps, norm_flow[val_ids], raw_flow[val_ids], norm_poi[val_ids], raw_poi[val_ids],
                          val_ids, poi_names_for_text, sequence_length, base_year, text_template)
    test_set = FlowDataset(time_steps, norm_flow[test_ids], raw_flow[test_ids], norm_poi[test_ids], raw_poi[test_ids],
                           test_ids, poi_names_for_text, sequence_length, base_year, text_template)

    return DataBundle(train_set, val_set, test_set, flow_scaler, poi_scaler, num_grids,
                      train_ids, val_ids, test_ids, time_steps, raw_flow, raw_poi)


# -------------------------
# Model components
# -------------------------

class GridEmbedding(nn.Module):
    def __init__(self, num_grids: int, embed_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_grids, embed_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self, grid_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(grid_ids)


class NumericPOIEncoder(nn.Module):
    def __init__(self, poi_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(poi_dim, hidden_dim * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TextSemanticProjector(nn.Module):
    def __init__(self, text_hidden_dim: int, hidden_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(text_hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
        )
        for m in self.proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TrainableTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, num_heads: int = 8, num_layers: int = 2, max_len: int = 128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        nn.init.xavier_uniform_(self.token_embedding.weight)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.token_embedding(input_ids) + self.pos_embedding(pos)
        key_padding_mask = attention_mask == 0
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        mask = attention_mask.unsqueeze(-1).float()
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class FeatureFusion(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 8, num_layers: int = 2):
        super().__init__()
        fusion_dim = hidden_dim * 4
        layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=num_heads,
            dim_feedforward=fusion_dim * 2,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Linear(fusion_dim // 2, fusion_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, time_emb: torch.Tensor, grid_emb: torch.Tensor, poi_text_emb: torch.Tensor, poi_num_emb: torch.Tensor) -> torch.Tensor:
        seq_len = time_emb.size(1)
        x = torch.cat([
            time_emb,
            grid_emb.unsqueeze(1).expand(-1, seq_len, -1),
            poi_text_emb.unsqueeze(1).expand(-1, seq_len, -1),
            poi_num_emb.unsqueeze(1).expand(-1, seq_len, -1),
        ], dim=-1)
        gate = self.gate(x)
        x = x * (0.5 + 0.5 * gate)
        x = self.transformer(x)
        return self.out_proj(x)


class IdentityConcatProjection(nn.Module):
    """A no-Transformer fusion ablation: gate/concat followed by projection only."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        fusion_dim = hidden_dim * 4
        self.out_proj = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, time_emb: torch.Tensor, grid_emb: torch.Tensor, poi_text_emb: torch.Tensor, poi_num_emb: torch.Tensor) -> torch.Tensor:
        seq_len = time_emb.size(1)
        x = torch.cat([
            time_emb,
            grid_emb.unsqueeze(1).expand(-1, seq_len, -1),
            poi_text_emb.unsqueeze(1).expand(-1, seq_len, -1),
            poi_num_emb.unsqueeze(1).expand(-1, seq_len, -1),
        ], dim=-1)
        return self.out_proj(x)


class MultiScaleFeatureExtractor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(input_dim, hidden_dim, kernel_size=7, padding=3)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, dropout=0.1, batch_first=True)
        for conv in [self.conv1, self.conv2, self.conv3]:
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.permute(0, 2, 1)
        c1 = F.gelu(self.conv1(x_t))
        c2 = F.gelu(self.conv2(x_t))
        c3 = F.gelu(self.conv3(x_t))
        out = ((c1 + c2 + c3) / 3.0).permute(0, 2, 1)
        attn_out, _ = self.attn(out, out, out)
        return F.gelu(out + attn_out)


class SingleScaleFeatureExtractor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.conv = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.conv(x.permute(0, 2, 1)).permute(0, 2, 1))


class SequenceDecoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, use_multiscale: bool = True, use_lstm: bool = True):
        super().__init__()
        self.use_lstm = use_lstm
        self.extractor = MultiScaleFeatureExtractor(input_dim, hidden_dim) if use_multiscale else SingleScaleFeatureExtractor(input_dim, hidden_dim)
        if use_lstm:
            self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        else:
            self.lstm = nn.Identity()
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
        )
        for m in self.out_proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.extractor(x)
        if self.use_lstm:
            x, _ = self.lstm(x)
        else:
            x = self.lstm(x)
        return self.out_proj(x).squeeze(-1)


class TimeSeriesGenerationModel(nn.Module):
    def __init__(
        self,
        num_grids: int,
        poi_dim: int,
        hidden_dim: int,
        time_dim: int,
        llm_backbone=None,
        text_encoder_kind: str = "llm",
        vocab_size: int = 0,
        use_text: bool = True,
        use_numeric: bool = True,
        use_time: bool = True,
        use_grid: bool = True,
        use_fusion_transformer: bool = True,
        use_multiscale_decoder: bool = True,
        use_lstm: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = llm_backbone
        self.hidden_dim = hidden_dim
        self.text_encoder_kind = text_encoder_kind
        self.use_text = use_text
        self.use_numeric = use_numeric
        self.use_time = use_time
        self.use_grid = use_grid

        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        self.time_projection = nn.Sequential(nn.Linear(time_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.poi_numeric_encoder = NumericPOIEncoder(poi_dim, hidden_dim)

        if use_text and text_encoder_kind == "llm":
            if llm_backbone is None:
                raise ValueError("llm_backbone is required for text_encoder_kind='llm'")
            text_hidden_size = llm_backbone.config.hidden_size
            self.text_projector = TextSemanticProjector(text_hidden_size, hidden_dim)
            self.trainable_text_encoder = None
        elif use_text and text_encoder_kind == "trainable_transformer":
            self.trainable_text_encoder = TrainableTextEncoder(vocab_size=vocab_size, hidden_dim=hidden_dim)
            self.text_projector = nn.Identity()
        else:
            self.trainable_text_encoder = None
            self.text_projector = nn.Identity()

        self.fusion = FeatureFusion(hidden_dim, num_heads=8, num_layers=2) if use_fusion_transformer else IdentityConcatProjection(hidden_dim)
        self.decoder = SequenceDecoder(hidden_dim, hidden_dim, use_multiscale=use_multiscale_decoder, use_lstm=use_lstm)

        for m in self.time_projection:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def masked_mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

    def forward(
        self,
        grid_ids: torch.Tensor,
        time_features: torch.Tensor,
        poi_numeric: torch.Tensor,
        poi_input_ids: torch.Tensor,
        poi_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz = grid_ids.size(0)
        device = grid_ids.device
        seq_len = time_features.size(1)

        grid_emb = self.grid_embedding(grid_ids) if self.use_grid else torch.zeros(bsz, self.hidden_dim, device=device)
        time_emb = self.time_projection(time_features) if self.use_time else torch.zeros(bsz, seq_len, self.hidden_dim, device=device)
        poi_num_emb = self.poi_numeric_encoder(poi_numeric) if self.use_numeric else torch.zeros(bsz, self.hidden_dim, device=device)

        if not self.use_text:
            poi_text_emb = torch.zeros(bsz, self.hidden_dim, device=device)
        elif self.text_encoder_kind == "llm":
            outputs = self.backbone(input_ids=poi_input_ids, attention_mask=poi_attention_mask, return_dict=True)
            pooled = self.masked_mean_pooling(outputs.last_hidden_state, poi_attention_mask)
            poi_text_emb = self.text_projector(pooled)
        elif self.text_encoder_kind == "trainable_transformer":
            pooled = self.trainable_text_encoder(poi_input_ids, poi_attention_mask)
            poi_text_emb = self.text_projector(pooled)
        else:
            raise ValueError(f"Unknown text_encoder_kind: {self.text_encoder_kind}")

        fused = self.fusion(time_emb, grid_emb, poi_text_emb, poi_num_emb)
        return self.decoder(fused)


# -------------------------
# Loss and metrics
# -------------------------

class StableLoss(nn.Module):
    def __init__(self, alpha: float = 0.6, beta: float = 0.3, gamma: float = 0.1, delta: float = 0.2):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        if self.alpha:
            loss = loss + self.alpha * F.mse_loss(pred, target)
        if self.beta:
            loss = loss + self.beta * F.l1_loss(pred, target)
        if self.gamma:
            loss = loss + self.gamma * F.smooth_l1_loss(pred, target, beta=0.1)
        if self.delta:
            pred_diff = pred[:, 1:] - pred[:, :-1]
            target_diff = target[:, 1:] - target[:, :-1]
            valid = (pred_diff.norm(dim=1) > 0) & (target_diff.norm(dim=1) > 0)
            if valid.sum() > 0:
                trend = F.cosine_embedding_loss(
                    pred_diff[valid], target_diff[valid],
                    torch.ones(valid.sum(), device=pred.device),
                    reduction="mean",
                )
            else:
                trend = torch.tensor(0.0, device=pred.device)
            loss = loss + self.delta * trend
        return loss


def get_loss(loss_variant: str) -> StableLoss:
    if loss_variant == "full":
        return StableLoss(0.6, 0.3, 0.1, 0.2)
    if loss_variant == "mse_only":
        return StableLoss(1.0, 0.0, 0.0, 0.0)
    if loss_variant == "no_trend":
        return StableLoss(0.6, 0.3, 0.1, 0.0)
    if loss_variant == "no_smooth":
        return StableLoss(0.6, 0.3, 0.0, 0.2)
    if loss_variant == "mse_mae":
        return StableLoss(0.7, 0.3, 0.0, 0.0)
    raise ValueError(f"Unknown loss_variant: {loss_variant}")


def compute_metrics_np(pred: np.ndarray, target: np.ndarray, prefix: str = "") -> Dict[str, float]:
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    err = pred - target
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(mse))
    if pred.size < 2 or np.std(pred) < 1e-12 or np.std(target) < 1e-12:
        pcc = 0.0
    else:
        pcc = float(np.corrcoef(pred.reshape(-1), target.reshape(-1))[0, 1])
        if np.isnan(pcc):
            pcc = 0.0
    denom = float(np.sum(np.abs(target)))
    wmape = float(np.sum(np.abs(err)) / max(denom, 1e-8))
    target_mean = float(np.mean(np.abs(target)))
    target_std = float(np.std(target))
    nrmse_mean = float(rmse / max(target_mean, 1e-8))
    nrmse_std = float(rmse / max(target_std, 1e-8))
    if pred.shape[1] >= 2:
        pred_sign = np.sign(np.diff(pred, axis=1))
        target_sign = np.sign(np.diff(target, axis=1))
        trend_acc = float(np.mean(pred_sign == target_sign))
    else:
        trend_acc = 0.0
    return {
        f"{prefix}mse": mse,
        f"{prefix}mae": mae,
        f"{prefix}rmse": rmse,
        f"{prefix}pcc": pcc,
        f"{prefix}wmape": wmape,
        f"{prefix}nrmse_mean": nrmse_mean,
        f"{prefix}nrmse_std": nrmse_std,
        f"{prefix}trend_acc": trend_acc,
    }


def inverse_scale(scaler: StandardScaler, arr: np.ndarray) -> np.ndarray:
    return scaler.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape)


# -------------------------
# Backbone construction
# -------------------------

def build_hf_tokenizer(tokenizer_path: str):
    if AutoTokenizer is None:
        raise ImportError("transformers is required for LLM variants")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_llm_backbone(model_path: str, tokenizer_path: str, mode: str, torch_dtype: str = "float32"):
    """mode: lora or frozen."""
    if AutoConfig is None or AutoModel is None:
        raise ImportError("transformers is required for LLM variants")
    config = AutoConfig.from_pretrained(model_path)
    dtype = torch.float16 if torch_dtype == "float16" else torch.float32
    backbone = AutoModel.from_pretrained(model_path, config=config, torch_dtype=dtype)

    if mode == "lora":
        if LoraConfig is None or get_peft_model is None:
            raise ImportError("peft is required for LoRA mode")
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            inference_mode=False,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],
        )
        backbone = get_peft_model(backbone, lora_config)
        backbone.print_trainable_parameters()
    elif mode == "frozen":
        for p in backbone.parameters():
            p.requires_grad = False
    else:
        raise ValueError(f"Unknown backbone mode: {mode}")
    tokenizer = build_hf_tokenizer(tokenizer_path)
    return backbone, tokenizer


# -------------------------
# Train and evaluate
# -------------------------

@dataclass
class RunConfig:
    data_dir: str
    model_path: str
    tokenizer_path: str
    out_dir: str
    flow_type: str
    flow_file: Optional[str]
    variant: str
    loss_variant: str
    split_type: str
    seed: int
    sequence_length: int
    base_year: int
    grid_rows: Optional[int]
    grid_cols: Optional[int]
    hidden_dim: int
    batch_size: int
    epochs: int
    patience: int
    accumulation_steps: int
    lr_main: float
    lr_lora: float
    max_text_length: int
    train_ratio: float
    val_ratio: float
    num_workers: int
    cuda_visible_devices: Optional[str]
    torch_dtype: str
    save_model: bool
    save_predictions: bool


def choose_variant_settings(variant: str) -> Dict[str, object]:
    settings = {
        "use_text": True,
        "use_numeric": True,
        "use_time": True,
        "use_grid": True,
        "use_fusion_transformer": True,
        "use_multiscale_decoder": True,
        "use_lstm": True,
        "text_encoder_kind": "llm",
        "llm_mode": "lora",
    }
    if variant == "full":
        pass
    elif variant == "frozen_llm":
        settings["llm_mode"] = "frozen"
    elif variant == "no_text":
        settings["use_text"] = False
        settings["text_encoder_kind"] = "zero"
        settings["llm_mode"] = "none"
    elif variant == "no_numeric":
        settings["use_numeric"] = False
    elif variant == "no_time":
        settings["use_time"] = False
    elif variant == "no_grid":
        settings["use_grid"] = False
    elif variant == "no_fusion_transformer":
        settings["use_fusion_transformer"] = False
    elif variant == "no_multiscale_decoder":
        settings["use_multiscale_decoder"] = False
    elif variant == "no_lstm":
        settings["use_lstm"] = False
    elif variant == "random_labels":
        pass
    elif variant == "counts_only_text":
        pass
    elif variant == "trainable_text_transformer":
        settings["text_encoder_kind"] = "trainable_transformer"
        settings["llm_mode"] = "none"
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return settings


def build_model_and_tokenizer(cfg: RunConfig, data: DataBundle, device: torch.device):
    settings = choose_variant_settings(cfg.variant)
    llm_mode = str(settings["llm_mode"])
    text_encoder_kind = str(settings["text_encoder_kind"])

    llm_backbone = None
    tokenizer = None
    vocab_size = 0

    if text_encoder_kind == "llm":
        llm_backbone, tokenizer = build_llm_backbone(cfg.model_path, cfg.tokenizer_path, llm_mode, torch_dtype=cfg.torch_dtype)
    elif text_encoder_kind == "trainable_transformer":
        # Build vocabulary from texts available in the current training split.
        tokenizer = SimpleTokenizer.build(data.train_set.poi_texts, min_freq=1, max_vocab_size=8000)
        vocab_size = len(tokenizer.vocab)
    else:
        tokenizer = NullTokenizer()

    model = TimeSeriesGenerationModel(
        num_grids=data.num_grids,
        poi_dim=len(POI_NAMES),
        hidden_dim=cfg.hidden_dim,
        time_dim=10,
        llm_backbone=llm_backbone,
        text_encoder_kind=text_encoder_kind,
        vocab_size=vocab_size,
        use_text=bool(settings["use_text"]),
        use_numeric=bool(settings["use_numeric"]),
        use_time=bool(settings["use_time"]),
        use_grid=bool(settings["use_grid"]),
        use_fusion_transformer=bool(settings["use_fusion_transformer"]),
        use_multiscale_decoder=bool(settings["use_multiscale_decoder"]),
        use_lstm=bool(settings["use_lstm"]),
    ).to(device)

    return model, tokenizer, settings


def make_optimizer(model: nn.Module, lr_main: float, lr_lora: float) -> AdamW:
    lora_params = []
    main_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(param)
        else:
            main_params.append(param)
    groups = []
    if main_params:
        groups.append({"params": main_params, "lr": lr_main})
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora})
    if not groups:
        raise ValueError("No trainable parameters found.")
    opt = AdamW(groups, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    for pg in opt.param_groups:
        pg["base_lr"] = pg["lr"]
    return opt


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, scaler: StandardScaler,
             device: torch.device) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    preds = []
    targets = []
    grid_ids = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            pred = model(
                grid_ids=batch["grid_id"],
                time_features=batch["time_features"],
                poi_numeric=batch["poi_numeric"],
                poi_input_ids=batch["poi_input_ids"],
                poi_attention_mask=batch["poi_attention_mask"],
            )
            target = batch["target_flow"]
            loss = criterion(pred, target)
            total_loss += loss.item() * target.size(0)
            preds.append(pred.detach().cpu().numpy())
            targets.append(target.detach().cpu().numpy())
            grid_ids.append(batch["grid_id"].detach().cpu().numpy())

    pred_norm = np.concatenate(preds, axis=0)
    target_norm = np.concatenate(targets, axis=0)
    ids = np.concatenate(grid_ids, axis=0)
    pred_raw = inverse_scale(scaler, pred_norm)
    target_raw = inverse_scale(scaler, target_norm)

    metrics = {"loss": total_loss / len(loader.dataset)}
    metrics.update(compute_metrics_np(pred_norm, target_norm, prefix="norm_"))
    metrics.update(compute_metrics_np(pred_raw, target_raw, prefix="raw_"))
    return metrics, pred_norm, target_norm, ids


def write_metrics_csv(path: str, rows: List[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    keys: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run(cfg: RunConfig) -> str:
    device = infer_device(cfg.cuda_visible_devices)
    set_seed(cfg.seed)

    run_name = f"{cfg.flow_type}/{cfg.split_type}/{cfg.variant}/loss_{cfg.loss_variant}/seed_{cfg.seed}"
    run_dir = os.path.join(cfg.out_dir, run_name)
    ensure_dir(run_dir)
    ensure_dir(os.path.join(run_dir, "checkpoints"))

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    data = load_data(
        data_dir=cfg.data_dir,
        flow_type=cfg.flow_type,
        flow_file=cfg.flow_file,
        variant=cfg.variant,
        seed=cfg.seed,
        sequence_length=cfg.sequence_length,
        split_type=cfg.split_type,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        poi_names=POI_NAMES,
        base_year=cfg.base_year,
        grid_rows=cfg.grid_rows,
        grid_cols=cfg.grid_cols,
    )

    model, tokenizer, variant_settings = build_model_and_tokenizer(cfg, data, device)
    collate_fn = build_collate_fn(tokenizer, max_text_length=cfg.max_text_length)

    train_loader = DataLoader(data.train_set, batch_size=cfg.batch_size, shuffle=True, pin_memory=True,
                              num_workers=cfg.num_workers, drop_last=True, collate_fn=collate_fn)
    val_loader = DataLoader(data.val_set, batch_size=cfg.batch_size * 2, shuffle=False, pin_memory=True,
                            num_workers=cfg.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(data.test_set, batch_size=cfg.batch_size * 2, shuffle=False, pin_memory=True,
                             num_workers=cfg.num_workers, collate_fn=collate_fn)

    optimizer = make_optimizer(model, cfg.lr_main, cfg.lr_lora)
    total_steps = max(1, len(train_loader) * cfg.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-6)
    criterion = get_loss(cfg.loss_variant)

    log_path = os.path.join(run_dir, "train.log")
    history_rows: List[Dict[str, object]] = []
    best_state_path = os.path.join(run_dir, "checkpoints", "best_model.pth")
    final_state_path = os.path.join(run_dir, "checkpoints", "final_model.pth")
    scaler_path = os.path.join(run_dir, "scalers.joblib")

    best_val_mse = float("inf")
    best_epoch = -1
    patience_counter = 0
    global_step = 0
    start_time = time.time()

    with open(log_path, "w", encoding="utf-8") as log_f:
        log_f.write(f"Run directory: {run_dir}\n")
        log_f.write(f"Device: {device}\n")
        if torch.cuda.is_available():
            free_mem_mb = torch.cuda.mem_get_info()[0] / 1024 ** 2
            log_f.write(f"Free CUDA memory: {free_mem_mb:.2f} MB\n")
        log_f.write(f"Variant settings: {json.dumps(variant_settings, ensure_ascii=False)}\n")
        log_f.write(f"Train/Val/Test grids: {len(data.train_ids)}/{len(data.val_ids)}/{len(data.test_ids)}\n")

    try:
        for epoch in range(cfg.epochs):
            model.train()
            total_train_loss = 0.0
            optimizer.zero_grad()

            for batch_idx, batch in enumerate(train_loader):
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                pred = model(
                    grid_ids=batch["grid_id"],
                    time_features=batch["time_features"],
                    poi_numeric=batch["poi_numeric"],
                    poi_input_ids=batch["poi_input_ids"],
                    poi_attention_mask=batch["poi_attention_mask"],
                )
                target = batch["target_flow"]
                loss = criterion(pred, target) / cfg.accumulation_steps
                loss.backward()

                if (batch_idx + 1) % cfg.accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1
                    if global_step <= warmup_steps:
                        scale = global_step / warmup_steps
                        for pg in optimizer.param_groups:
                            pg["lr"] = pg["base_lr"] * scale
                    else:
                        scheduler.step()

                total_train_loss += loss.item() * target.size(0) * cfg.accumulation_steps

            train_loss = total_train_loss / max(1, len(train_loader.dataset))
            val_metrics, _, _, _ = evaluate(model, val_loader, criterion, data.flow_scaler, device)
            test_metrics, _, _, _ = evaluate(model, test_loader, criterion, data.flow_scaler, device)

            row = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
            }
            history_rows.append(row)
            write_metrics_csv(os.path.join(run_dir, "history.csv"), history_rows)

            msg = (
                f"Epoch {epoch + 1:03d}/{cfg.epochs} | train_loss={train_loss:.6f} | "
                f"val_norm_mse={val_metrics['norm_mse']:.6f} val_raw_mae={val_metrics['raw_mae']:.6f} | "
                f"test_norm_mse={test_metrics['norm_mse']:.6f} test_raw_mae={test_metrics['raw_mae']:.6f}"
            )
            print(msg)
            with open(log_path, "a", encoding="utf-8") as log_f:
                log_f.write(msg + "\n")

            if val_metrics["norm_mse"] < best_val_mse:
                best_val_mse = val_metrics["norm_mse"]
                best_epoch = epoch + 1
                patience_counter = 0
                if cfg.save_model:
                    torch.save(get_trainable_state_dict(model), best_state_path)
                dump({"flow_scaler": data.flow_scaler, "poi_scaler": data.poi_scaler}, scaler_path)
            else:
                patience_counter += 1

            if patience_counter >= cfg.patience:
                print(f"Early stopping at epoch {epoch + 1}; best epoch = {best_epoch}")
                break

        if cfg.save_model:
            torch.save(get_trainable_state_dict(model), final_state_path)
            if os.path.exists(best_state_path):
                model.load_state_dict(torch.load(best_state_path, map_location=device), strict=False)

        val_metrics, val_pred_norm, val_target_norm, val_ids = evaluate(model, val_loader, criterion, data.flow_scaler, device)
        test_metrics, test_pred_norm, test_target_norm, test_ids = evaluate(model, test_loader, criterion, data.flow_scaler, device)

        val_pred_raw = inverse_scale(data.flow_scaler, val_pred_norm)
        val_target_raw = inverse_scale(data.flow_scaler, val_target_norm)
        test_pred_raw = inverse_scale(data.flow_scaler, test_pred_norm)
        test_target_raw = inverse_scale(data.flow_scaler, test_target_norm)

        elapsed = time.time() - start_time
        final_row = {
            "flow_type": cfg.flow_type,
            "variant": cfg.variant,
            "loss_variant": cfg.loss_variant,
            "split_type": cfg.split_type,
            "seed": cfg.seed,
            "best_epoch": best_epoch,
            "elapsed_sec": elapsed,
            "train_grids": len(data.train_ids),
            "val_grids": len(data.val_ids),
            "test_grids": len(data.test_ids),
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
        write_metrics_csv(os.path.join(run_dir, "metrics.csv"), [final_row])

        if cfg.save_predictions:
            np.savez_compressed(
                os.path.join(run_dir, "predictions_best.npz"),
                time_steps=data.time_steps,
                val_grid_ids=val_ids,
                test_grid_ids=test_ids,
                val_pred_norm=val_pred_norm,
                val_target_norm=val_target_norm,
                test_pred_norm=test_pred_norm,
                test_target_norm=test_target_norm,
                val_pred_raw=val_pred_raw,
                val_target_raw=val_target_raw,
                test_pred_raw=test_pred_raw,
                test_target_raw=test_target_raw,
                train_ids=data.train_ids,
                val_ids=data.val_ids,
                test_ids=data.test_ids,
            )

        with open(os.path.join(run_dir, "DONE.txt"), "w", encoding="utf-8") as f:
            f.write(f"Completed at {dt.datetime.now()}\nBest epoch: {best_epoch}\n")
        return run_dir

    except Exception as exc:
        with open(os.path.join(run_dir, "ERROR.txt"), "w", encoding="utf-8") as f:
            f.write(repr(exc))
        raise



# ============================================================
# One-file batch runner + aggregation utilities
# ============================================================

def run_dir_from_cfg(cfg: RunConfig) -> str:
    return os.path.join(
        cfg.out_dir,
        cfg.flow_type,
        cfg.split_type,
        cfg.variant,
        f"loss_{cfg.loss_variant}",
        f"seed_{cfg.seed}",
    )


def is_finished(cfg: RunConfig) -> bool:
    rd = run_dir_from_cfg(cfg)
    return os.path.exists(os.path.join(rd, "DONE.txt")) and os.path.exists(os.path.join(rd, "metrics.csv"))


def run_one_with_skip(cfg: RunConfig, skip_existing: bool = True) -> str:
    rd = run_dir_from_cfg(cfg)
    if skip_existing and is_finished(cfg):
        print(f"[SKIP] Existing finished run: {rd}")
        return rd
    print(
        f"[RUN] flow={cfg.flow_type}, split={cfg.split_type}, "
        f"variant={cfg.variant}, loss={cfg.loss_variant}, seed={cfg.seed}"
    )
    rd = run(cfg)
    # Important when running many experiments sequentially in one Python process.
    try:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return rd


def make_cfg_from_args(args, flow_type: str, variant: str, seed: int, split_type: str, loss_variant: str = "full") -> RunConfig:
    return RunConfig(
        data_dir=args.data_dir,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        out_dir=args.out_dir,
        flow_type=flow_type,
        flow_file=None,
        variant=variant,
        loss_variant=loss_variant,
        split_type=split_type,
        seed=seed,
        sequence_length=args.sequence_length,
        base_year=args.base_year,
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        accumulation_steps=args.accumulation_steps,
        lr_main=args.lr_main,
        lr_lora=args.lr_lora,
        max_text_length=args.max_text_length,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        cuda_visible_devices=args.cuda,
        torch_dtype=args.torch_dtype,
        save_model=args.save_model,
        save_predictions=args.save_predictions,
    )


def run_semantic_ablation(args) -> None:
    flows = args.flows
    seeds = args.seeds
    variants = ["frozen_llm", "random_labels", "counts_only_text"]
    for flow in flows:
        for variant in variants:
            for seed in seeds:
                cfg = make_cfg_from_args(args, flow, variant, seed, split_type="random", loss_variant="full")
                run_one_with_skip(cfg, skip_existing=args.skip_existing)


def run_spatial_block(args) -> None:
    flows = args.flows
    seeds = args.seeds
    for flow in flows:
        for seed in seeds:
            cfg = make_cfg_from_args(args, flow, "full", seed, split_type="spatial_block", loss_variant="full")
            run_one_with_skip(cfg, skip_existing=args.skip_existing)


def run_single_experiment(args) -> None:
    cfg = make_cfg_from_args(args, args.flow_type, args.variant, args.seed, args.split_type, args.loss_variant)
    run_one_with_skip(cfg, skip_existing=args.skip_existing)


# -------------------------
# Aggregation functions
# -------------------------

def _safe_std(x):
    import numpy as _np
    return float(_np.std(x, ddof=1)) if len(x) > 1 else 0.0


def _fmt_mean_std(mean, std):
    return f"{mean:.4f} ± {std:.4f}"


def collect_metrics(results_dir: str):
    import glob
    import pandas as pd
    files = glob.glob(os.path.join(results_dir, "**", "metrics.csv"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No metrics.csv found under: {results_dir}")
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["metrics_path"] = f
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def aggregate_df(df, group_cols):
    import pandas as pd
    metrics = [
        "val_norm_mse", "val_norm_mae", "val_norm_rmse", "val_norm_pcc",
        "test_norm_mse", "test_norm_mae", "test_norm_rmse", "test_norm_pcc",
        "test_raw_mse", "test_raw_mae", "test_raw_rmse", "test_raw_pcc",
        "test_raw_wmape", "test_raw_nrmse_mean", "test_raw_nrmse_std", "test_raw_trend_acc",
        "elapsed_sec",
    ]
    metrics = [m for m in metrics if m in df.columns]
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["n_runs"] = len(g)
        for m in metrics:
            row[f"{m}_mean"] = float(g[m].mean())
            row[f"{m}_std"] = _safe_std(g[m].values)
        rows.append(row)
    return pd.DataFrame(rows)


def add_best_marks(summary):
    out = summary.copy()
    group_cols = [c for c in ["flow_type", "split_type", "loss_variant"] if c in out.columns]
    if not group_cols:
        return out
    for metric, higher in [
        ("test_norm_mse_mean", False),
        ("test_norm_mae_mean", False),
        ("test_norm_pcc_mean", True),
        ("test_raw_mae_mean", False),
        ("test_raw_wmape_mean", False),
    ]:
        if metric not in out.columns:
            continue
        out[f"best_{metric}"] = False
        for _, idxs in out.groupby(group_cols).groups.items():
            vals = out.loc[idxs, metric]
            best_idx = vals.idxmax() if higher else vals.idxmin()
            out.loc[best_idx, f"best_{metric}"] = True
    return out


def significance_vs_full(df):
    import numpy as np
    import pandas as pd
    try:
        from scipy.stats import ttest_rel, wilcoxon
    except Exception:
        ttest_rel = None
        wilcoxon = None

    rows = []
    key_cols = ["flow_type", "split_type", "loss_variant"]
    metrics = [m for m in ["test_norm_mse", "test_norm_mae", "test_norm_pcc", "test_raw_mae", "test_raw_wmape"] if m in df.columns]
    for keys, g in df.groupby(key_cols, dropna=False):
        full = g[g["variant"] == "full"]
        if full.empty:
            continue
        for variant, gv in g.groupby("variant"):
            if variant == "full":
                continue
            for metric in metrics:
                merged = pd.merge(
                    full[["seed", metric]].rename(columns={metric: "full"}),
                    gv[["seed", metric]].rename(columns={metric: "variant"}),
                    on="seed",
                    how="inner",
                )
                if len(merged) < 2:
                    continue
                diff = merged["variant"].values - merged["full"].values
                higher_better = metric.endswith("pcc")
                if higher_better:
                    win_rate_full = float(np.mean(merged["full"].values > merged["variant"].values))
                else:
                    win_rate_full = float(np.mean(merged["full"].values < merged["variant"].values))
                row = {
                    "flow_type": keys[0],
                    "split_type": keys[1],
                    "loss_variant": keys[2],
                    "variant": variant,
                    "metric": metric,
                    "n_pairs": len(merged),
                    "mean_variant_minus_full": float(np.mean(diff)),
                    "std_variant_minus_full": _safe_std(diff),
                    "full_win_rate": win_rate_full,
                    "ttest_p": np.nan,
                    "wilcoxon_p": np.nan,
                }
                if ttest_rel is not None:
                    try:
                        row["ttest_p"] = float(ttest_rel(merged["variant"], merged["full"]).pvalue)
                    except Exception:
                        pass
                if wilcoxon is not None:
                    try:
                        row["wilcoxon_p"] = float(wilcoxon(merged["variant"], merged["full"]).pvalue)
                    except Exception:
                        pass
                rows.append(row)
    return pd.DataFrame(rows)


def write_paper_tables(summary, output_path: str) -> None:
    metric_cols = ["test_norm_mse", "test_norm_mae", "test_norm_pcc", "test_raw_mae", "test_raw_wmape"]
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Paper-ready tables\n\n")
        for (flow, split), g in summary.groupby(["flow_type", "split_type"], dropna=False):
            f.write(f"## {flow} | {split}\n\n")
            cols = ["variant", "loss_variant", "n_runs"]
            table = g[cols].copy()
            for m in metric_cols:
                mean_col, std_col = f"{m}_mean", f"{m}_std"
                if mean_col in g.columns:
                    table[m] = [_fmt_mean_std(a, b) for a, b in zip(g[mean_col], g[std_col])]
            f.write(table.to_csv(index=False, sep='\t'))
            f.write("\n\n")


def aggregate_results(results_dir: str, out_dir: Optional[str] = None) -> None:
    import pandas as pd
    if out_dir is None:
        out_dir = os.path.join(results_dir, "aggregated")
    os.makedirs(out_dir, exist_ok=True)
    df = collect_metrics(results_dir)
    df.to_csv(os.path.join(out_dir, "all_runs.csv"), index=False)
    group_cols = ["flow_type", "split_type", "variant", "loss_variant"]
    summary = aggregate_df(df, group_cols)
    summary = add_best_marks(summary)
    summary.to_csv(os.path.join(out_dir, "summary_by_variant.csv"), index=False)
    sig = significance_vs_full(df)
    sig.to_csv(os.path.join(out_dir, "significance_vs_full.csv"), index=False)
    write_paper_tables(summary, os.path.join(out_dir, "paper_tables.md"))
    print(f"[AGGREGATE] Saved outputs to: {out_dir}")


def print_status(results_dir: str) -> None:
    import glob
    metrics = glob.glob(os.path.join(results_dir, "**", "metrics.csv"), recursive=True)
    done = glob.glob(os.path.join(results_dir, "**", "DONE.txt"), recursive=True)
    errors = glob.glob(os.path.join(results_dir, "**", "ERROR.txt"), recursive=True)
    print(f"Results dir: {results_dir}")
    print(f"metrics.csv: {len(metrics)}")
    print(f"DONE.txt:    {len(done)}")
    print(f"ERROR.txt:   {len(errors)}")
    if errors:
        print("\nError files:")
        for p in errors[-20:]:
            print("  ", p)


def parse_onefile_args():
    p = argparse.ArgumentParser(
        description="One-file runner for the NEW ESWA LLM-Flow supplemental experiments."
    )
    p.add_argument(
        "--mode",
        type=str,
        default="all_new",
        choices=["one", "semantic", "spatial", "all_new", "aggregate", "status"],
        help="one: one run; semantic: frozen/random-label/counts-only; spatial: spatial block full; all_new: semantic+spatial+aggregate",
    )
    p.add_argument("--data_dir", type=str, default="/home/wenby/experiment/Llama3.2/data")
    p.add_argument("--model_path", type=str, default="/home/wenby/experiment/Llama3.2/model")
    p.add_argument("--tokenizer_path", type=str, default="/home/wenby/experiment/Llama3.2/tokenizer")
    p.add_argument("--out_dir", type=str, default="./results_eswa_new")
    p.add_argument("--cuda", type=str, default="1", help="Physical GPU id. Example: --cuda 1 uses physical cuda:1 via CUDA_VISIBLE_DEVICES=1.")
    p.add_argument("--flows", nargs="+", default=["inflow", "outflow"], choices=["inflow", "outflow"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 2025])

    # Only used in --mode one.
    p.add_argument("--flow_type", type=str, choices=["inflow", "outflow"], default="inflow")
    p.add_argument("--variant", type=str, default="full",
                   choices=["full", "frozen_llm", "no_text", "no_numeric", "no_time", "no_grid",
                            "no_fusion_transformer", "no_multiscale_decoder", "no_lstm",
                            "random_labels", "counts_only_text", "trainable_text_transformer"])
    p.add_argument("--loss_variant", type=str, default="full", choices=["full", "mse_only", "no_trend", "no_smooth", "mse_mae"])
    p.add_argument("--split_type", type=str, default="random", choices=["random", "spatial_block"])
    p.add_argument("--seed", type=int, default=42)

    # Training and data settings.
    p.add_argument("--sequence_length", type=int, default=168)
    p.add_argument("--base_year", type=int, default=2024)
    p.add_argument("--grid_rows", type=int, default=None)
    p.add_argument("--grid_cols", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--accumulation_steps", type=int, default=4)
    p.add_argument("--lr_main", type=float, default=1e-4)
    p.add_argument("--lr_lora", type=float, default=2e-5)
    p.add_argument("--max_text_length", type=int, default=128)
    p.add_argument("--train_ratio", type=float, default=0.70)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--torch_dtype", type=str, default="float32", choices=["float32", "float16"])
    p.add_argument("--save_model", type=parse_bool, default=True, help="Saved model is trainable-params only, not full Llama weights.")
    p.add_argument("--save_predictions", type=parse_bool, default=True)
    p.add_argument("--skip_existing", type=parse_bool, default=True)
    return p.parse_args()


def main_onefile() -> None:
    args = parse_onefile_args()
    # Physical GPU selection. Inside the process, this GPU will usually appear as cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

    print(f"[DEVICE] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"[MODE] {args.mode}")

    if args.mode == "one":
        run_single_experiment(args)
    elif args.mode == "semantic":
        run_semantic_ablation(args)
    elif args.mode == "spatial":
        run_spatial_block(args)
    elif args.mode == "all_new":
        run_semantic_ablation(args)
        run_spatial_block(args)
        aggregate_results(args.out_dir)
    elif args.mode == "aggregate":
        aggregate_results(args.out_dir)
    elif args.mode == "status":
        print_status(args.out_dir)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main_onefile()
