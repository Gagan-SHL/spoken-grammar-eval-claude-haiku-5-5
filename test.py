"""Spoken grammar scorer (1-5) from a 16 kHz mono wav and its transcript.

This file is self-contained. The code above the TRAIN-ONLY marker (data pipeline,
model, metrics, checkpoint helpers) is identical in test.py; test.py adds only the
inference entry point. Usage: python train.py --help

Manifest CSV (train and validation): columns id, path, transcript, score.
`path` is relative to --audio_root (or absolute). Extra columns are ignored.
"""
import argparse
import csv
import math
import os
import random
import time
from collections import Counter

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

SAMPLE_RATE = 16000
SCORE_MIN, SCORE_MAX = 1, 5
REQUIRED_COLUMNS = ("id", "path", "transcript", "score")
MIN_AUDIO_SEC = 0.2
ENCODER_PREFIXES = ("audio_enc.", "text_enc.")


# ----------------------------------------------------------------- utilities
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def freeze(module):
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def count_params(model):
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return frozen, trainable


# ----------------------------------------------------------------- data
def parse_score(raw):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None, "score not numeric"
    if not math.isfinite(v) or not v.is_integer():
        return None, "score not an integer"
    v = int(v)
    if not SCORE_MIN <= v <= SCORE_MAX:
        return None, f"score {v} outside 1..5"
    return v, None


def validate_row(row, audio_root):
    """Return (record, None) for a usable row, or (None, reason) otherwise."""
    sid = (row.get("id") or "").strip()
    if not sid:
        return None, "empty id"
    transcript = (row.get("transcript") or "").strip()
    if not transcript:
        return None, "empty transcript"
    score, err = parse_score(row.get("score"))
    if err:
        return None, err
    rel = (row.get("path") or "").strip()
    if not rel:
        return None, "empty path"
    path = rel if os.path.isabs(rel) else os.path.join(audio_root, rel)
    if not os.path.isfile(path):
        return None, "missing file"
    try:
        info = sf.info(path)
    except Exception as exc:  # corrupt or non-audio file
        return None, f"unreadable audio ({type(exc).__name__})"
    if info.samplerate != SAMPLE_RATE:
        return None, f"sample rate {info.samplerate} (need {SAMPLE_RATE})"
    if info.channels != 1:
        return None, f"{info.channels} channels (need mono)"
    if info.frames / info.samplerate < MIN_AUDIO_SEC:
        return None, f"audio shorter than {MIN_AUDIO_SEC} s"
    record = {"id": sid, "path": path, "transcript": transcript, "score": float(score)}
    return record, None


def load_manifest(csv_path, audio_root):
    """Read a manifest in file order. Returns (valid_records, skipped)."""
    records, skipped = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{csv_path}: missing columns {missing}")
        for line_no, row in enumerate(reader, start=2):  # line 1 is the header
            record, reason = validate_row(row, audio_root)
            if record is None:
                skipped.append((line_no, row.get("id"), reason))
            else:
                records.append(record)
    return records, skipped


def report_skipped(name, records, skipped):
    print(f"[data] {name}: {len(records)} valid rows, {len(skipped)} skipped")
    for reason, count in Counter(r for _, _, r in skipped).most_common():
        print(f"[data]   {count} x {reason}")
    for line_no, sid, reason in skipped[:5]:
        print(f"[data]   e.g. line {line_no} id={sid!r}: {reason}")


def augment_waveform(wav, rng):
    """Random gain in [-6, 6] dB, then Gaussian noise at SNR in [15, 30] dB."""
    gain_db = rng.uniform(-6.0, 6.0)
    wav = wav * np.float32(10.0 ** (gain_db / 20.0))
    snr_db = rng.uniform(15.0, 30.0)
    power = float(np.mean(wav.astype(np.float64) ** 2))
    if power > 0.0:  # digital silence has no signal power to scale noise against
        noise_std = math.sqrt(power / (10.0 ** (snr_db / 10.0)))
        wav = wav + (rng.standard_normal(wav.shape[0]) * noise_std).astype(np.float32)
    return wav.astype(np.float32)


class SpokenGrammarDataset(Dataset):
    """Reads each wav lazily. Augmentation uses an RNG keyed on (seed, epoch, index),
    so every sample gets its own draw regardless of which worker loads it, and a
    fixed seed reproduces a run exactly. Augmentation is only enabled for training."""

    def __init__(self, records, max_audio_sec, augment=False, seed=0):
        self.records = records
        self.max_frames = int(round(max_audio_sec * SAMPLE_RATE))
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        # Read only the first max_audio_sec seconds (truncation).
        wav, sr = sf.read(rec["path"], frames=self.max_frames, dtype="float32", always_2d=False)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{rec['path']}: sample rate {sr}")
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, idx])
            wav = augment_waveform(wav, rng)
        # Pre-processing: clip to the valid PCM range. We deliberately do not
        # peak- or z-normalise per utterance, which would undo the gain augmentation.
        wav = np.clip(wav, -1.0, 1.0).astype(np.float32)
        return {
            "id": rec["id"],
            "score": rec["score"],
            "text": rec["transcript"],
            "wav": torch.from_numpy(wav),
            "index": idx,
        }


class Collator:
    """Tokenises transcripts. A class (not a lambda) so it pickles for workers."""

    def __init__(self, tokenizer, max_text_tokens):
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "right"  # the GRU packing assumes right padding
        self.max_text_tokens = max_text_tokens

    def __call__(self, batch):
        enc = self.tokenizer(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=self.max_text_tokens,
            return_tensors="pt",
        )
        return {
            "ids": [b["id"] for b in batch],
            "indices": [b["index"] for b in batch],
            "scores": torch.tensor([b["score"] for b in batch], dtype=torch.float32),
            "wavs": [b["wav"] for b in batch],
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }


# ----------------------------------------------------------------- model
class AudioStream(nn.Module):
    def __init__(self, n_layers, in_dim, d, nhead, dropout):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_layers))  # one scalar per layer
        self.proj = nn.Linear(in_dim, d)
        self.tf = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=4 * d, dropout=dropout, batch_first=True
        )
        self.pool = nn.Linear(d, 1)

    def forward(self, states):
        """states: list (one per clip) of (L, T_i, H) frozen hidden states."""
        w = torch.softmax(self.layer_w, dim=0)
        seqs = [(w[:, None, None] * s).sum(0) for s in states]  # each (T_i, H)
        lengths = torch.tensor([s.shape[0] for s in seqs])
        x = pad_sequence(seqs, batch_first=True)  # (B, T, H)
        pad = torch.arange(x.shape[1])[None, :] >= lengths[:, None]  # True = padding
        x = self.tf(self.proj(x), src_key_padding_mask=pad)
        scores = self.pool(x).squeeze(-1).masked_fill(pad, float("-inf"))
        att = torch.softmax(scores, dim=1)
        a = (att.unsqueeze(-1) * x).sum(1)  # masked attention pooling
        return a, x, ~pad


class TextStream(nn.Module):
    def __init__(self, n_layers, in_dim, d):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.proj = nn.Linear(in_dim, d)
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.pool_proj = nn.Linear(2 * d, d)

    def forward(self, states, mask):
        """states: (L, B, T, H) frozen hidden states; mask: (B, T), right-padded."""
        w = torch.softmax(self.layer_w, dim=0)
        x = self.proj((w[:, None, None, None] * states).sum(0))
        m = mask.bool()
        lengths = m.sum(1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)  # packed => padding affects neither direction
        seq, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        mf = m.unsqueeze(-1).to(seq.dtype)
        mean = (seq * mf).sum(1) / mf.sum(1).clamp(min=1.0)
        mx = seq.masked_fill(~m.unsqueeze(-1), float("-inf")).max(dim=1).values
        t = self.pool_proj(torch.cat([mean, mx], dim=-1))
        return t, seq, m


class CrossModalAttention(nn.Module):
    def __init__(self, d, nhead, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, text_seq, text_mask, audio_seq, audio_mask):
        # Queries: text tokens. Keys/values: audio frames (padding masked out).
        out, _ = self.attn(
            query=text_seq, key=audio_seq, value=audio_seq, key_padding_mask=~audio_mask
        )
        h = self.norm(text_seq + out)
        mf = text_mask.unsqueeze(-1).to(h.dtype)
        return (h * mf).sum(1) / mf.sum(1).clamp(min=1.0)


class GatedFusion(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.gate = nn.Linear(3 * d, 3 * d)  # one logit per (source, dimension)

    def forward(self, a, t, c):
        srcs = torch.stack([a, t, c], dim=1)  # (B, 3, d)
        logits = self.gate(torch.cat([a, t, c], dim=-1)).view(-1, 3, self.d)
        weights = torch.softmax(logits, dim=1)  # sums to 1 across the 3 sources
        return (weights * srcs).sum(1), weights


class ScoreHead(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x):
        # Bounded output: 1 + 4 * sigmoid(z) always lies in [1, 5].
        z = self.net(x).squeeze(-1)
        return SCORE_MIN + (SCORE_MAX - SCORE_MIN) * torch.sigmoid(z)


class SpokenGrammarScorer(nn.Module):
    def __init__(self, audio_enc, text_enc, d=256, nhead=4, dropout=0.1):
        super().__init__()
        assert d % 2 == 0, "d must be even (the BiGRU splits d across two directions)"
        self.audio_enc = freeze(audio_enc)
        self.text_enc = freeze(text_enc)
        self.audio_stream = AudioStream(
            audio_enc.config.num_hidden_layers + 1, audio_enc.config.hidden_size, d, nhead, dropout
        )
        self.text_stream = TextStream(
            text_enc.config.num_hidden_layers + 1, text_enc.config.hidden_size, d
        )
        self.cross = CrossModalAttention(d, nhead, dropout)
        self.fusion = GatedFusion(d)
        self.head = ScoreHead(d, dropout)

    def train(self, mode=True):
        super().train(mode)
        self.audio_enc.eval()  # frozen encoders stay in eval mode (no dropout)
        self.text_enc.eval()
        return self

    @torch.no_grad()
    def encode_audio(self, wavs):
        # One clip at a time: wav2vec2-base uses group norm in its conv front-end,
        # so zero-padded batches would leak padding into real frames.
        states = []
        for w in wavs:
            hs = self.audio_enc(w.unsqueeze(0), output_hidden_states=True).hidden_states
            states.append(torch.stack(hs, dim=0)[:, 0])  # (L, T_i, H)
        return states

    @torch.no_grad()
    def encode_text(self, input_ids, attention_mask):
        hs = self.text_enc(
            input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
        ).hidden_states
        return torch.stack(hs, dim=0)  # (L, B, T, H)

    def forward(self, wavs, input_ids, attention_mask):
        a, a_seq, a_mask = self.audio_stream(self.encode_audio(wavs))
        t, t_seq, t_mask = self.text_stream(self.encode_text(input_ids, attention_mask), attention_mask)
        c = self.cross(t_seq, t_mask, a_seq, a_mask)
        fused, gate = self.fusion(a, t, c)
        return self.head(fused), gate


def build_model(config):
    audio_enc = AutoModel.from_pretrained(config["audio_model"])
    text_enc = AutoModel.from_pretrained(config["text_model"])
    return SpokenGrammarScorer(
        audio_enc, text_enc, d=config["d"], nhead=config["nhead"], dropout=config["dropout"]
    )


def save_checkpoint(path, model, config, extra):
    """Stores trainable weights only; frozen encoders are re-downloaded by name."""
    state = {k: v for k, v in model.state_dict().items() if not k.startswith(ENCODER_PREFIXES)}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"config": config, "model_state": state, **extra}, path)


def load_checkpoint_into(model, ckpt):
    result = model.load_state_dict(ckpt["model_state"], strict=False)
    bad_missing = [k for k in result.missing_keys if not k.startswith(ENCODER_PREFIXES)]
    if bad_missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: missing={bad_missing} unexpected={result.unexpected_keys}")
    return model


# ----------------------------------------------------------------- metrics
def pearson_r(pred, target):
    if len(pred) < 2:
        return float("nan")
    p = pred - pred.mean()
    t = target - target.mean()
    denom = math.sqrt(float((p * p).sum()) * float((t * t).sum()))
    if denom == 0.0:  # constant predictions or targets: correlation undefined
        return float("nan")
    return float((p * t).sum() / denom)


def rmse(pred, target):
    return float(np.sqrt(np.mean((pred - target) ** 2)))


@torch.no_grad()
def run_inference(model, loader):
    """Returns ids, file indices, targets, predictions and mean gate weight per source."""
    model.eval()
    ids, indices, ys, ps = [], [], [], []
    gate_sum = np.zeros(3)
    gate_n = 0
    for batch in loader:
        pred, gate = model(batch["wavs"], batch["input_ids"], batch["attention_mask"])
        ids += batch["ids"]
        indices += batch["indices"]
        ys.append(batch["scores"].numpy())
        ps.append(pred.numpy())
        gate_sum += gate.sum(dim=(0, 2)).numpy()
        gate_n += gate.shape[0] * gate.shape[2]
    return {
        "ids": ids,
        "indices": np.array(indices),
        "y": np.concatenate(ys).astype(np.float64),
        "p": np.concatenate(ps).astype(np.float64),
        "gate_mean": gate_sum / max(gate_n, 1),
    }


# ----------------------------------------------------------------- inference
def parse_args():
    p = argparse.ArgumentParser(description="Score a manifest CSV with a trained checkpoint.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--audio_root", default=".")
    p.add_argument("--out_csv", default="preds.csv")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    config = ckpt["config"]  # model hyper-parameters and encoder names come from training
    model = load_checkpoint_into(build_model(config), ckpt)
    print(f"[ckpt] loaded {args.ckpt} (trained epoch {ckpt.get('epoch')}, "
          f"val Pearson {ckpt.get('val_pearson')}, val RMSE {ckpt.get('val_rmse')})")
    frozen, trainable = count_params(model)
    print(f"[model] frozen params: {frozen:,}  trainable params: {trainable:,}")

    records, skipped = load_manifest(args.csv, args.audio_root)
    report_skipped("input", records, skipped)
    if not records:
        raise SystemExit("no usable rows")
    tokenizer = AutoTokenizer.from_pretrained(config["text_model"])
    ds = SpokenGrammarDataset(records, config["max_audio_sec"], augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers,
                        collate_fn=Collator(tokenizer, config["max_text_tokens"]))
    res = run_inference(model, loader)

    # Write in the original file order (valid rows only; skipped rows are reported above).
    order = np.argsort(res["indices"], kind="stable")
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "true_score", "pred_score"])
        for i in order:
            writer.writerow([res["ids"][i], int(res["y"][i]), f"{res['p'][i]:.6f}"])

    r = pearson_r(res["p"], res["y"])
    e = rmse(res["p"], res["y"])
    print(f"[test] n={len(res['y'])}  Pearson r={r:.4f}  RMSE={e:.4f}  "
          f"pred range=[{res['p'].min():.3f}, {res['p'].max():.3f}]")
    print(f"[test] wrote {args.out_csv} ({len(order)} rows, original file order)")


if __name__ == "__main__":
    main()
