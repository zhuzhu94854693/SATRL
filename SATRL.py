# python SATRL.py \
#   --dataset SECOND \
#   --data-root  /home/user/storage/mainBack/zly/uscdcode/gongkai/data/SECOND \
#   --model-dir  /home/user/storage/mainBack/zly/uscdcode/gongkai/data/dinov3-vitl16-pretrain-sat493m \
#   --flair-weights /home/user/storage/mainBack/zly/uscdcode/gongkai/data/FLAIR-INC_rgb_15cl_mitb5-unet_weights.pth \
#   --output-dir /home/user/storage/mainBack/zly/uscdcode/gongkai/result/SECOND/out_second \
#   --image-size 512 \
#   --epochs 20 \
#   --batch-size 1 \
#   --workers 2 \
#   --lr 1e-4 \
#   --temperature 10.0 \
#   --min-lr 1e-6 \
#   --amp
#
# python SATRL.py \
#   --dataset Landsat_SCD \
#   --data-root  /home/user/storage/mainBack/zly/uscdcode/gongkai/data/Landsat \
#   --model-dir  /home/user/storage/mainBack/zly/uscdcode/gongkai/data/dinov3-vitl16-pretrain-sat493m \
#   --output-dir /home/user/storage/mainBack/zly/uscdcode/gongkai/result/Landsat/out_landsat \
#   --image-size 512 \
#   --epochs 2 \
#   --batch-size 1 \
#   --workers 2 \
#   --lr 5e-5 \
#   --min-lr 1e-6 \
#   --temperature 10.0 \
#   --amp

# -*- coding: utf-8 -*-
"""
Unified unsupervised SCD for SECOND and Landsat_SCD.

Only dataset-dependent part: semantic mapping.
  SECOND (teacher)    -> identity mapping
  Landsat (prototype) -> Hungarian mapping on val changed pixels

Shared everywhere:
  DINOv3 backbone, network, pseudo labels (Otsu + 85th-pct fallback),
  loss = BCE + Dice, CosineAnnealingLR, checkpoint selection by val Fscd.
"""

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoModel, AutoImageProcessor


# =====================================================================
# Dataset configs
# =====================================================================
@dataclass
class DatasetConfig:
    name: str
    data_root: str
    num_semantic_classes: int
    semantic_names: list
    palette: np.ndarray
    scalar_to_id: dict = None
    ignore_label: int = 255
    color_tolerance: int = 45
    semantic_source: str = "prototype"   # "teacher" | "prototype"
    flair_weights: str = None

    @property
    def num_scd_classes(self):
        return 1 + self.num_semantic_classes ** 2


SECOND_CFG = DatasetConfig(
    name="SECOND",
    data_root="/home/user/storage/mainBack/zly/uscdcode/our/data/SECOND",
    num_semantic_classes=6,
    semantic_names=["unchanged/white", "water", "ground",
                    "low vegetation", "tree", "building", "sports field"],
    palette=np.asarray([
        [255, 255, 255], [0, 0, 255], [128, 128, 128],
        [0, 128, 0], [0, 255, 0], [128, 0, 0], [255, 0, 0],
    ], dtype=np.uint8),
    semantic_source="teacher",
    flair_weights="/home/user/storage/mainBack/zly/uscdcode/our/data/"
                  "FLAIR-INC_rgb_15cl_mitb5-unet_weights.pth",
)

LANDSAT_CFG = DatasetConfig(
    name="Landsat_SCD",
    data_root="/home/user/storage/mainBack/zly/uscdcode/our/data/Landsat",
    num_semantic_classes=4,
    semantic_names=["unchanged", "stable_vegetation", "cropland", "urban", "water"],
    palette=np.asarray([
        [255, 255, 255], [0, 155, 0], [255, 165, 0],
        [230, 30, 100], [0, 170, 240],
    ], dtype=np.uint8),
    scalar_to_id={0: 0, 10: 1, 20: 2, 30: 3, 40: 4},
    semantic_source="prototype",
)


# =====================================================================
# Utilities
# =====================================================================
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def resolve_child_dir(parent: Path, name: str) -> Path:
    direct = parent / name
    if direct.is_dir():
        return direct
    if parent.is_dir():
        target = name.casefold()
        for child in parent.iterdir():
            if child.is_dir() and child.name.casefold() == target:
                return child
    return direct


def index_by_stem(folder: Path):
    return {p.stem.casefold(): p for p in list_images(folder)}


def find_label_file(folder: Path, image_path: Path):
    if not folder.exists():
        return None
    exact = folder / image_path.name
    if exact.exists():
        return exact
    return index_by_stem(folder).get(image_path.stem.casefold())


# =====================================================================
# Image / mask loading
# =====================================================================
def pil_rgb_tensor(path: Path, size: int):
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def pil_binary_mask(path: Path, size: int):
    with Image.open(path) as im:
        im = im.convert("L").resize((size, size), Image.Resampling.NEAREST)
        arr = np.asarray(im, dtype=np.uint8)
    return torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)


def pil_semantic_mask(path: Path, size: int, cfg: DatasetConfig):
    C = cfg.num_semantic_classes
    ignore = cfg.ignore_label
    with Image.open(path) as im:
        mode = im.mode
        if mode in ("L", "I", "I;16", "F", "P") and cfg.scalar_to_id is not None:
            raw = np.asarray(im)
            raw = np.asarray(Image.fromarray(raw).resize(
                (size, size), Image.Resampling.NEAREST)).astype(np.int64)
            labels = np.full(raw.shape, ignore, dtype=np.int64)
            for value, cid in cfg.scalar_to_id.items():
                labels[raw == value] = cid
            for cid in range(C):
                labels[raw == cid] = cid
        else:
            im = im.convert("RGB").resize((size, size), Image.Resampling.NEAREST)
            arr = np.asarray(im, dtype=np.int16)
            pixels = arr.reshape(-1, 1, 3)
            palette = cfg.palette.astype(np.int16).reshape(1, C + 1, 3)
            dist = np.sqrt(((pixels - palette) ** 2).sum(axis=2))
            nearest = dist.argmin(axis=1).astype(np.int64)
            min_d = dist.min(axis=1)
            labels = nearest.reshape(size, size)
            labels.reshape(-1)[min_d > float(cfg.color_tolerance)] = ignore
    return torch.from_numpy(labels.astype(np.int64))


def semantic_ids_to_rgb(pred_sem, cfg: DatasetConfig,
                        semantic_mapping=None, change_mask=None):
    pred_sem = np.asarray(pred_sem, dtype=np.int64)
    C = cfg.num_semantic_classes
    if semantic_mapping is None:
        semantic_mapping = np.arange(1, C + 1, dtype=np.int64)
    else:
        semantic_mapping = np.asarray(semantic_mapping, dtype=np.int64)
    if semantic_mapping.shape != (C,):
        raise ValueError(f"mapping must be ({C},), got {semantic_mapping.shape}")
    class_ids = semantic_mapping[pred_sem]
    if change_mask is not None:
        class_ids = class_ids.copy()
        class_ids[~np.asarray(change_mask, dtype=bool)] = 0
    return cfg.palette[class_ids]


# =====================================================================
# Dataset
# =====================================================================
class UnifiedSCDDataset(Dataset):
    def __init__(self, cfg: DatasetConfig, split, image_size, training=False):
        self.cfg = cfg; self.split = split
        self.image_size = image_size; self.training = training

        root = Path(cfg.data_root)
        split_dir = resolve_child_dir(root, split)
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Cannot find split dir: {root / split}")

        self.a_dir = resolve_child_dir(split_dir, "im1")
        self.b_dir = resolve_child_dir(split_dir, "im2")
        self.change_dir = resolve_child_dir(split_dir, "label")
        self.sem1_dir = resolve_child_dir(split_dir, "label1")
        self.sem2_dir = resolve_child_dir(split_dir, "label2")

        if not self.a_dir.is_dir() or not self.b_dir.is_dir():
            raise FileNotFoundError(f"im1/im2 missing under {split_dir}")

        self.samples = []
        b_index = index_by_stem(self.b_dir)
        for a_path in list_images(self.a_dir):
            b_path = self.b_dir / a_path.name
            if not b_path.exists():
                b_path = b_index.get(a_path.stem.casefold())
            if b_path is None or not b_path.exists():
                print(f"[Warning] no im2 pair for {a_path.name}; skipped.")
                continue
            if training:
                self.samples.append((a_path, b_path, None, None, None))
            else:
                self.samples.append((
                    a_path, b_path,
                    find_label_file(self.change_dir, a_path),
                    find_label_file(self.sem1_dir, a_path),
                    find_label_file(self.sem2_dir, a_path),
                ))
        if not self.samples:
            raise RuntimeError(f"No valid im1/im2 pairs in {split_dir}")

        print(f"[{cfg.name}/{split}] paired images: {len(self.samples)}")
        if not training:
            n_c = sum(s[2] is not None for s in self.samples)
            n_s = sum(s[3] is not None and s[4] is not None for s in self.samples)
            n_all = sum(s[2] is not None and s[3] is not None and s[4] is not None
                        for s in self.samples)
            print(f"  change labels: {n_c}, sem pairs: {n_s}, triplets: {n_all}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        a_path, b_path, change_path, sem1_path, sem2_path = self.samples[index]
        a = pil_rgb_tensor(a_path, self.image_size)
        b = pil_rgb_tensor(b_path, self.image_size)

        if self.training:
            if random.random() < 0.5:
                a, b = torch.flip(a, [2]), torch.flip(b, [2])
            if random.random() < 0.5:
                a, b = torch.flip(a, [1]), torch.flip(b, [1])
            k = random.randint(0, 3)
            if k:
                a = torch.rot90(a, k, [1, 2])
                b = torch.rot90(b, k, [1, 2])
            return a, b, a_path.name

        has_change = change_path is not None
        has_sem = sem1_path is not None and sem2_path is not None
        change = (pil_binary_mask(change_path, self.image_size) if has_change
                  else torch.zeros(1, self.image_size, self.image_size))
        sem1 = (pil_semantic_mask(sem1_path, self.image_size, self.cfg) if has_sem
                else torch.full((self.image_size, self.image_size),
                                self.cfg.ignore_label, dtype=torch.long))
        sem2 = (pil_semantic_mask(sem2_path, self.image_size, self.cfg) if has_sem
                else torch.full((self.image_size, self.image_size),
                                self.cfg.ignore_label, dtype=torch.long))
        return (a, b, change, sem1, sem2,
                torch.tensor(has_change, dtype=torch.bool),
                torch.tensor(has_sem, dtype=torch.bool),
                a_path.name)


# =====================================================================
# Frozen DINOv3
# =====================================================================
class DINOv3FeatureExtractor(nn.Module):
    def __init__(self, model_dir, device):
        super().__init__()
        model_path = Path(model_dir)
        if not model_path.exists() or not (model_path / "config.json").exists():
            raise FileNotFoundError(f"invalid DINOv3 dir: {model_dir}")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.backbone = AutoModel.from_pretrained(
            str(model_path), local_files_only=True, torch_dtype=dtype)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.patch_size = int(getattr(self.backbone.config, "patch_size", 16))
        self.hidden_size = int(getattr(self.backbone.config, "hidden_size", 1024))
        try:
            proc = AutoImageProcessor.from_pretrained(
                str(model_path), local_files_only=True)
            mean = getattr(proc, "image_mean", [0.430, 0.411, 0.296])
            std = getattr(proc, "image_std", [0.213, 0.156, 0.143])
        except Exception as exc:
            print(f"[Warning] processor config missing, SAT-493M defaults: {exc}")
            mean = [0.430, 0.411, 0.296]; std = [0.213, 0.156, 0.143]
        self.register_buffer("mean",
            torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False)
        self.register_buffer("std",
            torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False)
        print(f"DINOv3 loaded: hidden={self.hidden_size}, patch={self.patch_size}")

    def train(self, mode=True):
        super().train(False); self.backbone.eval(); return self

    @torch.no_grad()
    def forward(self, images):
        h, w = images.shape[-2:]
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(f"{h}x{w} not divisible by patch {self.patch_size}")
        x = (images.float() - self.mean) / self.std
        tokens = self.backbone(pixel_values=x).last_hidden_state
        gh, gw = h // self.patch_size, w // self.patch_size
        n = gh * gw
        if tokens.shape[1] < n:
            raise RuntimeError(f"tokens {tokens.shape[1]} < patches {n}")
        patch = tokens[:, -n:, :]
        return patch.transpose(1, 2).reshape(
            images.shape[0], self.hidden_size, gh, gw).float()


# =====================================================================
# Conv block
# =====================================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.GELU())

    def forward(self, x):
        return self.block(x)


# =====================================================================
# FLAIR teacher (SECOND only)
# =====================================================================
class FLAIRSemanticTeacher(nn.Module):
    ACTIVE_CHANNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17]

    GROUPS = {
        0: [4, 12],              # water
        1: [1, 3, 11, 13],       # ground
        2: [7, 8, 9, 10],        # low vegetation
        3: [5, 6],               # tree
        4: [0, 17],              # building
        5: [2],                  # sports proxy
    }

    def __init__(self, weights_path):
        super().__init__()
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(f"FLAIR weights missing: {weights_path}")
        try:
            import segmentation_models_pytorch as smp
        except Exception as exc:
            raise ImportError(
                "Need segmentation-models-pytorch + timm. "
                "pip install segmentation-models-pytorch==0.3.4 timm==0.9.2"
            ) from exc

        self.model = smp.Unet(encoder_name="mit_b5", encoder_weights=None,
                              in_channels=3, classes=19, activation=None)
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        state = self._clean_state_dict(self._extract_state_dict(ckpt))
        model_state = self.model.state_dict()
        matched = {k: v for k, v in state.items()
                   if k in model_state and torch.is_tensor(v)
                   and model_state[k].shape == v.shape}
        total = sum(v.numel() for v in model_state.values())
        hit = sum(model_state[k].numel() for k in matched)
        coverage = hit / max(total, 1)
        if coverage < 0.70:
            raise RuntimeError(f"FLAIR coverage too low: {coverage:.2%}")
        self.model.load_state_dict(matched, strict=False)
        if not any(k.startswith("segmentation_head.") for k in matched):
            raise RuntimeError("FLAIR segmentation_head not loaded.")
        print(f"FLAIR loaded: coverage={coverage:.2%}")

        mean = torch.tensor([105.08, 110.87, 101.82]).view(1, 3, 1, 1) / 255.0
        std = torch.tensor([52.17, 45.38, 44.00]).view(1, 3, 1, 1) / 255.0
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

    @staticmethod
    def _extract_state_dict(ckpt):
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model_state_dict", "model", "net"):
                value = ckpt.get(key)
                if isinstance(value, dict) and value:
                    if any(torch.is_tensor(v) for v in value.values()):
                        return value
            if any(torch.is_tensor(v) for v in ckpt.values()):
                return ckpt
        raise RuntimeError("Cannot identify state_dict.")

    @staticmethod
    def _clean_state_dict(state):
        prefixes = ("module.", "model.", "net.", "network.",
                    "segmentation_model.", "seg_model.")
        cleaned = {}
        for key, value in state.items():
            if not torch.is_tensor(value):
                continue
            new_key = key
            changed = True
            while changed:
                changed = False
                for prefix in prefixes:
                    if new_key.startswith(prefix):
                        new_key = new_key[len(prefix):]
                        changed = True
                        break
            cleaned[new_key] = value
        return cleaned

    def train(self, mode=True):
        super().train(False); self.model.eval(); return self

    @torch.no_grad()
    def forward(self, images):
        x = (images.float() - self.mean) / self.std
        logits = self.model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        active = torch.softmax(logits[:, self.ACTIVE_CHANNELS].float(), dim=1)
        active_index = {c: i for i, c in enumerate(self.ACTIVE_CHANNELS)}
        grouped = []
        for sec_cls in range(6):
            positions = [active_index[ch] for ch in self.GROUPS[sec_cls]]
            grouped.append(active[:, positions].sum(dim=1, keepdim=True))
        out = torch.cat(grouped, dim=1)
        return out / out.sum(dim=1, keepdim=True).clamp_min(1e-8)


# =====================================================================
# Unified network
# =====================================================================
class UnifiedDINOSCDNet(nn.Module):
    def __init__(self, model_dir, cfg: DatasetConfig, device, temperature=10.0):
        super().__init__()
        self.cfg = cfg
        self.C = cfg.num_semantic_classes
        self.temperature = temperature
        self.backbone = DINOv3FeatureExtractor(model_dir, device)
        dim = self.backbone.hidden_size

        self.proj = nn.Sequential(
            nn.Conv2d(dim, 128, 1, bias=False),
            nn.BatchNorm2d(128), nn.GELU())

        self.semantic_teacher = None
        self.semantic_prototypes = None

        if cfg.semantic_source == "teacher":
            self.semantic_teacher = FLAIRSemanticTeacher(cfg.flair_weights)
        else:
            self.semantic_prototypes = nn.Parameter(torch.empty(self.C, 128))
            nn.init.xavier_uniform_(self.semantic_prototypes)

        self.change_decoder = nn.Sequential(
            ConvBlock(128 * 3 + self.C + 1, 192),
            ConvBlock(192, 128),
            nn.Conv2d(128, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if self.semantic_teacher is not None:
            self.semantic_teacher.eval()
        return self

    def _semantic_from_prototype(self, feature):
        z = F.normalize(self.proj(feature), dim=1)
        protos = F.normalize(self.semantic_prototypes, dim=1)
        logits = F.conv2d(z, protos[:, :, None, None]) * self.temperature
        return z, torch.softmax(logits, dim=1)

    def forward(self, a, b):
        bs = a.shape[0]
        both = torch.cat([a, b], dim=0)
        feats = self.backbone(both)
        f1, f2 = feats[:bs], feats[bs:]

        if self.semantic_teacher is not None:
            z1 = self.proj(f1); z2 = self.proj(f2)
            with torch.no_grad():
                tp = self.semantic_teacher(both)
            t1, t2 = tp[:bs], tp[bs:]
            ts = z1.shape[-2:]
            p1 = F.interpolate(t1, ts, mode="bilinear", align_corners=False)
            p2 = F.interpolate(t2, ts, mode="bilinear", align_corners=False)
            p1 = p1 / p1.sum(1, keepdim=True).clamp_min(1e-8)
            p2 = p2 / p2.sum(1, keepdim=True).clamp_min(1e-8)
        else:
            z1, p1 = self._semantic_from_prototype(f1)
            z2, p2 = self._semantic_from_prototype(f2)

        f1n = F.normalize(f1, dim=1); f2n = F.normalize(f2, dim=1)
        distance = (1.0 - (f1n * f2n).sum(dim=1, keepdim=True)).clamp(0, 2)
        sem_diff = (0.5 * torch.abs(p1 - p2).sum(dim=1, keepdim=True)).clamp(0, 1)

        dmin = distance.amin(dim=(2, 3), keepdim=True)
        dmax = distance.amax(dim=(2, 3), keepdim=True)
        dnorm = (distance - dmin) / (dmax - dmin).clamp_min(1e-6)
        change_score = (0.5 * dnorm + 0.5 * sem_diff).clamp(0, 1)

        dec_in = torch.cat([z1, z2, torch.abs(z1 - z2),
                            torch.abs(p1 - p2), distance], dim=1)
        change_logits = self.change_decoder(dec_in)

        out = {
            "change_logits": change_logits,
            "sem1_logits": torch.log(p1.clamp_min(1e-8)),
            "sem2_logits": torch.log(p2.clamp_min(1e-8)),
            "sem1_prob": p1, "sem2_prob": p2,
            "distance": distance,
            "semantic_difference": sem_diff,
            "change_score": change_score,
        }
        if self.semantic_prototypes is not None:
            out["prototypes"] = self.semantic_prototypes
        return out

    def trainable_state_dict(self):
        d = {"proj": self.proj.state_dict(),
             "change_decoder": self.change_decoder.state_dict()}
        if self.semantic_prototypes is not None:
            d["semantic_prototypes"] = self.semantic_prototypes.detach().cpu()
        return d

    def load_trainable_state_dict(self, state):
        self.proj.load_state_dict(state["proj"])
        self.change_decoder.load_state_dict(state["change_decoder"])
        if self.semantic_prototypes is not None and "semantic_prototypes" in state:
            self.semantic_prototypes.data.copy_(
                state["semantic_prototypes"].to(self.semantic_prototypes.device))


# =====================================================================
# Pseudo labels (shared)
# =====================================================================
@torch.no_grad()
def make_pseudo_change(score):
    outs = []
    for s in score.detach():
        x = s.flatten().float()
        lo, hi = x.min(), x.max()
        if float((hi - lo).item()) < 1e-6:
            outs.append(torch.zeros_like(s)); continue
        hist = torch.histc(x, bins=128, min=float(lo), max=float(hi))
        prob = hist / hist.sum().clamp_min(1.0)
        centers = torch.linspace(float(lo), float(hi), 128, device=x.device)
        omega = torch.cumsum(prob, dim=0)
        mu = torch.cumsum(prob * centers, dim=0)
        mu_t = mu[-1]
        between = (mu_t * omega - mu) ** 2 / (omega * (1 - omega)).clamp_min(1e-8)
        between[-1] = 0.0
        thr = centers[torch.argmax(between)]
        t = (s >= thr).float()
        r = float(t.mean())
        if r < 0.02 or r > 0.50:
            threshold = torch.quantile(x, 0.85)
            t = (s >= threshold).float()
        outs.append(t)
    return torch.stack(outs, dim=0)

def unsupervised_losses(outputs, pseudo_change):
    """
    Loss = BCE + 0.5 * Dice + 0.5 * TemporalSemanticConsistency.

    TemporalSemanticConsistency:
        L_cons = mean over pseudo-unchanged pixels of |p1 - p2|_1 / 2.
    For the teacher branch, p1/p2 come from a frozen FLAIR model under
    no_grad, so L_cons contributes zero gradient (SECOND is unaffected).
    For the prototype branch, L_cons trains semantic_prototypes so that
    the two dates agree on pseudo-unchanged pixels (Landsat learns).
    """
    logits = outputs["change_logits"].float()
    target = F.interpolate(pseudo_change.float(),
                           size=logits.shape[-2:], mode="nearest").clamp(0, 1)

    # 1) BCE
    bce = F.binary_cross_entropy_with_logits(logits, target)

    # 2) Dice
    prob = torch.sigmoid(logits)
    dice = 1.0 - ((2 * (prob * target).sum(dim=(1, 2, 3)) + 1.0)
                  / (prob.sum(dim=(1, 2, 3))
                     + target.sum(dim=(1, 2, 3)) + 1.0)).mean()

    # 3) Temporal semantic consistency on pseudo-unchanged pixels
    p1 = outputs["sem1_prob"].float()
    p2 = outputs["sem2_prob"].float()
    pseudo_sem = F.interpolate(pseudo, size=p1.shape[-2:], mode="nearest") \
        if False else F.interpolate(target, size=p1.shape[-2:], mode="nearest")
    unchanged = 1.0 - pseudo_sem
    cons_map = torch.abs(p1 - p2).mean(dim=1, keepdim=True)  # /2 baked in
    cons = (cons_map * unchanged).sum() / unchanged.sum().clamp_min(1.0)

    loss = bce + 0.5 * dice + 0.5 * cons
    return loss, {
        "bce": float(bce.detach()),
        "dice": float(dice.detach()),
        "consistency": float(cons.detach()),
        "semantic_difference": float(outputs["semantic_difference"].mean().detach()),
    }

# =====================================================================
# Metrics
# =====================================================================
def binary_counts(pred, target):
    pred = np.asarray(pred).astype(bool)
    target = np.asarray(target).astype(bool)
    tp = int(np.logical_and(pred, target).sum())
    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())
    tn = int(np.logical_and(~pred, ~target).sum())
    return tp, fp, fn, tn


def binary_metrics(c):
    tp, fp, fn, tn = c
    p = tp / (tp + fp + 1e-8); r = tp / (tp + fn + 1e-8)
    f1 = 2 * p * r / (p + r + 1e-8)
    iou_c = tp / (tp + fp + fn + 1e-8)
    iou_u = tn / (tn + fp + fn + 1e-8)
    miou = 0.5 * (iou_c + iou_u)
    oa = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    return {"precision": float(p), "recall": float(r), "F1": float(f1),
            "IoU_changed": float(iou_c), "IoU_unchanged": float(iou_u),
            "mIoU": float(miou), "OA": float(oa)}


def hungarian_mapping(confusion):
    try:
        from scipy.optimize import linear_sum_assignment
        C = confusion.shape[0]
        rows, cols = linear_sum_assignment(-confusion)
        mapping = np.arange(1, C + 1, dtype=np.int64)
        for r, c in zip(rows, cols):
            mapping[r] = c + 1
        return mapping
    except Exception as exc:
        print(f"[Warning] scipy unavailable, greedy mapping: {exc}")
        C = confusion.shape[0]
        mapping = np.zeros(C, dtype=np.int64)
        used = set()
        for r in range(C):
            for c in np.argsort(confusion[r])[::-1]:
                if int(c) not in used:
                    used.add(int(c)); mapping[r] = int(c) + 1; break
        return mapping


def fast_hist(pred, label, n):
    pred = np.asarray(pred, dtype=np.int64).ravel()
    label = np.asarray(label, dtype=np.int64).ravel()
    valid = (pred >= 0) & (pred < n) & (label >= 0) & (label < n)
    return np.bincount(n * pred[valid] + label[valid],
                       minlength=n * n).reshape(n, n)


def calculate_scd_metrics(hist):
    """
    SCD metrics:
        OA, Precision, Recall, Score, Fscd

    SCD mIoU is not returned, printed, logged, or exported.

    Important:
        The original Score formula is retained to preserve
        the existing experimental results:
            Score = 0.3 * original_mIoU_component + 0.7 * SeK
    """
    h = hist.astype(np.float64)
    total = h.sum()

    if total <= 0:
        return {
            "OA": 0.0,
            "Precision": 0.0,
            "Recall": 0.0,
            "Score": 0.0,
            "Fscd": 0.0,
        }

    # 1. Overall Accuracy
    oa = np.trace(h) / (total + 1e-10)

    # 2. Unchanged and changed IoU components
    # These are retained internally to preserve the original Score.
    tp0 = h[0, 0]
    fp0 = h[0, :].sum() - tp0
    fn0 = h[:, 0].sum() - tp0

    iou_unchanged = tp0 / (
        tp0 + fp0 + fn0 + 1e-10
    )

    tp_changed = h[1:, 1:].sum()
    fp_changed = h[1:, 0].sum()
    fn_changed = h[0, 1:].sum()

    iou_changed = tp_changed / (
        tp_changed + fp_changed + fn_changed + 1e-10
    )

    # Original IoU component used in Score.
    score_iou_component = 0.5 * (
        iou_unchanged + iou_changed
    )

    # 3. SeK
    hh = h.copy()
    hh[0, 0] = 0.0
    ht = hh.sum()

    if ht > 0:
        rho = np.trace(hh) / (ht + 1e-10)

        eta = (
            (hh.sum(axis=1) * hh.sum(axis=0)).sum()
            / (ht ** 2 + 1e-10)
        )

        kappa = (rho - eta) / (1.0 - eta + 1e-10)

        sek = np.exp(iou_changed - 1.0) * kappa
    else:
        sek = 0.0

    # 4. Original SCD Score
    score = (
        0.3 * score_iou_component
        + 0.7 * sek
    )

    # 5. SCD Precision and Recall
    stp = np.trace(h[1:, 1:])

    precision = stp / (
        h[1:, :].sum() + 1e-10
    )

    recall = stp / (
        h[:, 1:].sum() + 1e-10
    )

    # 6. Fscd
    fscd = (
        2.0 * precision * recall
        / (precision + recall + 1e-10)
    )

    return {
        "OA": float(oa),
        "Precision": float(precision),
        "Recall": float(recall),
        "Score": float(score),
        "Fscd": float(fscd),
    }

# =====================================================================
# Prediction
# =====================================================================
@torch.no_grad()
def semantic_predictions(model, a, b, image_size, device):
    amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        out = model(a, b)
    cl = F.interpolate(out["change_logits"], (image_size, image_size),
                       mode="bilinear", align_corners=False)
    s1 = F.interpolate(out["sem1_logits"], (image_size, image_size),
                       mode="bilinear", align_corners=False)
    s2 = F.interpolate(out["sem2_logits"], (image_size, image_size),
                       mode="bilinear", align_corners=False)
    binary_logits = torch.cat([torch.zeros_like(cl), cl], dim=1)
    pred_c = binary_logits.argmax(dim=1).unsqueeze(1).cpu().numpy().astype(np.uint8)
    return (pred_c,
            s1.argmax(dim=1).cpu().numpy().astype(np.int64),
            s2.argmax(dim=1).cpu().numpy().astype(np.int64))


# =====================================================================
# Calibration: ONLY dataset-dependent part
#   teacher -> identity;  prototype -> Hungarian on val changed pixels
# =====================================================================
@torch.no_grad()
def calibrate_semantic_mapping(model, loader, device, image_size, cfg):
    C = cfg.num_semantic_classes
    if cfg.semantic_source == "teacher":
        print("\n=== SECOND: identity semantic mapping ===")
        print("mapping:", list(range(1, C + 1)))
        return np.arange(1, C + 1, dtype=np.int64)

    model.eval()
    conf = np.zeros((C, C), dtype=np.int64)
    for batch in tqdm(loader, desc="Val mapping", leave=False):
        a, b, gc, gs1, gs2, hc, hs, names = batch
        a = a.to(device); b = b.to(device)
        _, pred_1, pred_2 = semantic_predictions(model, a, b, image_size, device)
        gc_n = gc.numpy()[:, 0] > 0.5
        gs1_n = gs1.numpy(); gs2_n = gs2.numpy()
        for i in range(len(names)):
            if not (bool(hc[i]) and bool(hs[i])):
                continue
            changed = gc_n[i]
            for ps, gs in ((pred_1[i], gs1_n[i]), (pred_2[i], gs2_n[i])):
                valid = changed & (gs >= 1) & (gs <= C) & (gs != cfg.ignore_label)
                if valid.any():
                    flat = ps[valid].astype(np.int64) * C + gs[valid].astype(np.int64) - 1
                    conf += np.bincount(flat, minlength=C * C).reshape(C, C)
    if conf.sum() == 0:
        print("[Warning] no valid val changed pixels; identity mapping.")
        return np.arange(1, C + 1, dtype=np.int64)
    mapping = hungarian_mapping(conf)
    print("\n=== Landsat: prototype->class mapping ===")
    print("mapping:", mapping.tolist())
    return mapping


# =====================================================================
# Evaluation (shared)
# =====================================================================
@torch.no_grad()
def evaluate_split(model, loader, device, image_size, cfg: DatasetConfig,
                   save_dir=None, semantic_mapping=None):
    model.eval()
    C = cfg.num_semantic_classes; N = cfg.num_scd_classes
    if semantic_mapping is None:
        export_mapping = np.arange(1, C + 1, dtype=np.int64)
    else:
        export_mapping = np.asarray(semantic_mapping, dtype=np.int64)

    save_dir = Path(save_dir) if save_dir else None
    if save_dir is not None:
        chg_dir = save_dir / "test_change"
        t1_dir = save_dir / "test_t1_semantics"
        t2_dir = save_dir / "test_t2_semantics"
        for d in (chg_dir, t1_dir, t2_dir):
            d.mkdir(parents=True, exist_ok=True)

    binary_total = [0, 0, 0, 0]
    has_bin = False; has_sem = False
    sem_conf = np.zeros((C, C), dtype=np.int64)

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        a, b, gc, gs1, gs2, hc, hs, names = batch
        a = a.to(device); b = b.to(device)
        pred_c, pred_1, pred_2 = semantic_predictions(model, a, b, image_size, device)
        gc_n = gc.numpy(); gs1_n = gs1.numpy(); gs2_n = gs2.numpy()

        for i, name in enumerate(names):
            pc = pred_c[i, 0].astype(bool)
            if bool(hc[i]):
                has_bin = True
                c = binary_counts(pc, gc_n[i, 0] > 0.5)
                binary_total = [x + y for x, y in zip(binary_total, c)]
            if bool(hs[i]):
                has_sem = True
                gt_changed = gc_n[i, 0] > 0.5
                for ps, gs in ((pred_1[i], gs1_n[i]), (pred_2[i], gs2_n[i])):
                    valid = (gt_changed & (gs >= 1) & (gs <= C)
                             & (gs != cfg.ignore_label))
                    if valid.any():
                        flat = ps[valid].astype(np.int64) * C + gs[valid].astype(np.int64) - 1
                        sem_conf += np.bincount(flat, minlength=C * C).reshape(C, C)
            if save_dir is not None:
                stem = Path(name).stem
                Image.fromarray((pred_c[i, 0].astype(np.uint8) * 255), mode="L").save(
                    chg_dir / f"{stem}.png")
                t1_rgb = semantic_ids_to_rgb(pred_1[i], cfg, export_mapping, change_mask=pc)
                t2_rgb = semantic_ids_to_rgb(pred_2[i], cfg, export_mapping, change_mask=pc)
                Image.fromarray(t1_rgb, mode="RGB").save(t1_dir / f"{stem}.png")
                Image.fromarray(t2_rgb, mode="RGB").save(t2_dir / f"{stem}.png")

    result = {}
    if has_bin:
        result["binary"] = binary_metrics(binary_total)
    if has_sem:
        result["semantic_confusion"] = sem_conf
    if not has_sem or sem_conf.sum() == 0:
        return result
    result["semantic_mapping"] = export_mapping

    scd_hist = np.zeros((N, N), dtype=np.int64)
    for batch in tqdm(loader, desc="SCD pass", leave=False):
        a, b, gc, gs1, gs2, hc, hs, names = batch
        a = a.to(device); b = b.to(device)
        pred_c, pred_1, pred_2 = semantic_predictions(model, a, b, image_size, device)
        gc_n = gc.numpy(); g1_n = gs1.numpy(); g2_n = gs2.numpy()
        for i in range(len(names)):
            if not (bool(hc[i]) and bool(hs[i])):
                continue
            gcm = gc_n[i, 0] > 0.5
            g1, g2 = g1_n[i], g2_n[i]
            valid_sem = (g1 >= 1) & (g1 <= C) & (g2 >= 1) & (g2 <= C) \
                        & (g1 != cfg.ignore_label) & (g2 != cfg.ignore_label)
            gt_t = np.zeros_like(g1, dtype=np.int64)
            valid_changed = gcm & valid_sem
            gt_t[valid_changed] = (g1[valid_changed] - 1) * C + g2[valid_changed]
            m1 = export_mapping[pred_1[i]]
            m2 = export_mapping[pred_2[i]]
            pt = ((m1 - 1) * C + m2).astype(np.int64)
            pt[~pred_c[i, 0].astype(bool)] = 0
            valid_pixels = (~gcm) | valid_sem
            scd_hist += fast_hist(pt[valid_pixels], gt_t[valid_pixels], N)
    if scd_hist.sum() > 0:
        result["scd_confusion"] = scd_hist
        result["scd"] = calculate_scd_metrics(scd_hist)
    return result


# =====================================================================
# Printing & export
# =====================================================================
def print_bcd_metrics(m, title="BCD"):
    print("\n" + "=" * 65 + f"\n{title}\n" + "=" * 65)
    for k, v in m.items():
        print(f"{k:15s}: {v:.6f}")
    print("=" * 65)


def print_scd_metrics(m, title="SCD"):
    print("\n" + "=" * 75 + f"\n{title}\n" + "=" * 75)
    for k, v in m.items():
        print(f"{k:15s}: {v:.6f}")
    print("=" * 75)


def save_test_metrics_txt(result, save_path, cfg, num_samples=None):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(f"{cfg.name} TEST METRICS\n" + "=" * 72 + "\n")
        if num_samples is not None:
            f.write(f"Test Samples: {num_samples}\n")
        f.write("\n[BCD]\n")
        if "binary" in result:
            for k, v in result["binary"].items():
                f.write(f"{k:15s}: {v:.6f}\n")
        else:
            f.write("unavailable\n")
        f.write("\n[SCD]\n")
        if "scd" in result:
            for k, v in result["scd"].items():
                f.write(f"{k:15s}: {v:.6f}\n")
        else:
            f.write("unavailable\n")
        f.write(f"\n[Semantic source: {cfg.semantic_source}]\n")
        mapping = result.get("semantic_mapping",
                             np.arange(1, cfg.num_semantic_classes + 1))
        for g, c in enumerate(mapping):
            f.write(f"group {g} -> class {int(c)} "
                    f"({cfg.semantic_names[int(c)]})\n")
    print(f"[Saved] {save_path}")


def make_loader(dataset, batch_size, shuffle, workers, device):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=(device.type == "cuda"),
                      drop_last=False, persistent_workers=(workers > 0))


# =====================================================================
# Training (shared)
# =====================================================================
def train(args):
    seed_everything(args.seed)
    cfg = SECOND_CFG if args.dataset == "SECOND" else LANDSAT_CFG
    if args.data_root:
        cfg.data_root = args.data_root
    if args.flair_weights and args.dataset == "SECOND":
        cfg.flair_weights = args.flair_weights

    print(f"\nDataset: {cfg.name} | sem classes: {cfg.num_semantic_classes}"
          f" | SCD classes: {cfg.num_scd_classes}"
          f" | semantic source: {cfg.semantic_source}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if args.image_size % 16 != 0:
        raise ValueError("--image-size must be divisible by 16.")

    train_set = UnifiedSCDDataset(cfg, args.train_split, args.image_size, True)
    train_loader = make_loader(train_set, args.batch_size, True, args.workers, device)

    val_loader = None
    val_dir = resolve_child_dir(Path(cfg.data_root), args.val_split)
    if val_dir.is_dir() and (val_dir / "im1").is_dir() and (val_dir / "im2").is_dir():
        val_set = UnifiedSCDDataset(cfg, args.val_split, args.image_size, False)
        val_loader = make_loader(val_set, 1, False, args.workers, device)

    model = UnifiedDINOSCDNet(args.model_dir, cfg, device,
                              temperature=args.temperature).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.epochs, 1), eta_min=args.min_lr)

    scaler = torch.amp.GradScaler("cuda",
        enabled=(device.type == "cuda" and args.amp))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "tensorboard"
    writer = SummaryWriter(log_dir=str(log_dir))
    print("TensorBoard:", log_dir)

    best_fscd = -1e9
    best_path = output_dir / "best_model.pth"

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            running = {"total": 0.0}
            steps = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
            for a, b, _names in pbar:
                a = a.to(device, non_blocking=True); b = b.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=(device.type == "cuda" and args.amp)):
                    out = model(a, b)
                    pseudo = make_pseudo_change(out["change_score"])
                    loss, items = unsupervised_losses(out, pseudo)
                if not torch.isfinite(loss):
                    print("[Warning] non-finite loss; skip.")
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                scaler.step(opt); scaler.update()

                running["total"] += float(loss.detach())
                for k, v in items.items():
                    running[k] = running.get(k, 0.0) + v
                steps += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            scheduler.step()

            denom = max(steps, 1)
            log = {k: v / denom for k, v in running.items()}
            print(f"\nEpoch {epoch}: " +
                  ", ".join(f"{k}={v:.4f}" for k, v in log.items()))
            for k, v in log.items():
                writer.add_scalar(f"Train/{k}", v, epoch)

            current_fscd = -1e9
            if val_loader is not None:
                mapping = calibrate_semantic_mapping(
                    model, val_loader, device, args.image_size, cfg)
                val = evaluate_split(model, val_loader, device, args.image_size,
                                     cfg, save_dir=None, semantic_mapping=mapping)
                if "binary" in val:
                    print_bcd_metrics(val["binary"], title=f"Epoch {epoch} Val BCD")
                    for k, v in val["binary"].items():
                        writer.add_scalar(f"Val/BCD/{k}", v, epoch)
                if "scd" in val:
                    print_scd_metrics(val["scd"], title=f"Epoch {epoch} Val SCD")
                    current_fscd = val["scd"]["Fscd"]
                    for k, v in val["scd"].items():
                        writer.add_scalar(f"Val/SCD/{k}", v, epoch)
                writer.flush()

            if current_fscd > best_fscd:
                best_fscd = current_fscd
                torch.save({
                    "epoch": epoch,
                    "heads": model.trainable_state_dict(),
                    "best_fscd": best_fscd,
                }, best_path)
                print(f"Saved checkpoint: {best_path} (Fscd={best_fscd:.6f})")

        if not best_path.exists():
            torch.save({
                "epoch": args.epochs,
                "heads": model.trainable_state_dict(),
                "best_fscd": best_fscd,
            }, best_path)

        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ckpt["heads"])
        print(f"\nLoaded best epoch {ckpt['epoch']} (Fscd={ckpt.get('best_fscd', -1):.6f})")

        semantic_mapping = np.arange(1, cfg.num_semantic_classes + 1, dtype=np.int64)
        if val_loader is not None:
            semantic_mapping = calibrate_semantic_mapping(
                model, val_loader, device, args.image_size, cfg)
            final_val = evaluate_split(model, val_loader, device, args.image_size,
                                       cfg, save_dir=output_dir / "val_predictions",
                                       semantic_mapping=semantic_mapping)
            if "binary" in final_val:
                print_bcd_metrics(final_val["binary"], title="Final Val BCD")
            if "scd" in final_val:
                print_scd_metrics(final_val["scd"], title="Final Val SCD")

        test_dir = resolve_child_dir(Path(cfg.data_root), args.test_split)
        if test_dir.is_dir() and (test_dir / "im1").is_dir() and (test_dir / "im2").is_dir():
            test_set = UnifiedSCDDataset(cfg, args.test_split, args.image_size, False)
            test_loader = make_loader(test_set, 1, False, args.workers, device)
            test_res = evaluate_split(model, test_loader, device, args.image_size,
                                      cfg, save_dir=output_dir,
                                      semantic_mapping=semantic_mapping)
            if "binary" in test_res:
                print_bcd_metrics(test_res["binary"], title=f"{cfg.name} Test BCD")
            if "scd" in test_res:
                print_scd_metrics(test_res["scd"], title=f"{cfg.name} Test SCD")
            save_test_metrics_txt(test_res, output_dir / "test_metrics.txt",
                                  cfg, num_samples=len(test_set))
            print("\nExports:", output_dir)
        else:
            print("[Warning] test im1/im2 missing; skip test.")

        print("\nFinished. Outputs:", output_dir)
    finally:
        writer.close()


# =====================================================================
# CLI
# =====================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Unified unsupervised SCD: SECOND / Landsat, BCE+Dice only")
    p.add_argument("--dataset", type=str, default="SECOND",
                   choices=["SECOND", "Landsat_SCD"])
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--model-dir", type=str,
                   default="/home/user/storage/mainBack/zly/uscdcode/our/data/"
                           "dinov3-vitl16-pretrain-sat493m")
    p.add_argument("--flair-weights", type=str, default=None,
                   help="Only used when --dataset SECOND.")
    p.add_argument("--train-split", type=str, default="train")
    p.add_argument("--val-split", type=str, default="val")
    p.add_argument("--test-split", type=str, default="test")
    p.add_argument("--output-dir", type=str,
                   default="/home/user/storage/mainBack/zly/uscdresult/unified")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--amp", dest="amp", action="store_true")
    g.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())