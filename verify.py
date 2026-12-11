"""Verification suite for train.py / test.py. Run on CPU (Colab) with real pretrained
wav2vec2-base and bert-base-uncased weights. Builds synthetic audio and manifests,
including deliberately invalid rows, and checks each requirement from the spec.

Usage (from the directory holding train.py and test.py):  python verify.py
"""
import csv
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

import train as T

torch.manual_seed(0)
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


W = os.path.join(os.getcwd(), "vwork")
shutil.rmtree(W, ignore_errors=True)
os.makedirs(os.path.join(W, "audio"))
SR = 16000


def tone(sec, sr=SR, f=220.0, amp=0.3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


# ------------------------------------------------------------ synthetic data
GOOD_SEC = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 1.2, 2.2, 3.3, 4.4]
TEXTS = [
    "i goes to the shop yesterday and buy some bread",
    "she have two dog and they is very big",
    "we was going to the park when it started to rain",
    "the book which I read it last week was good",
    "he don't know nothing about that place",
    "yesterday we eat dinner at home with friends",
    "there is many people waiting outside the station",
    "they has finished the project before the deadline",
    "my brother always forget his keys in the car",
    "the children played outside until it got dark",
    "I am agree with you but the plan are risky",
    "if I would have time I will help you tomorrow",
]
SCORES = [2, 3, 1, 4, 2, 3, 2, 4, 3, 1, 2, 3]
for i, sec in enumerate(GOOD_SEC):
    sf.write(os.path.join(W, "audio", f"g{i}.wav"), tone(sec, seed=i, f=150 + 20 * i), SR, subtype="PCM_16")
sf.write(os.path.join(W, "audio", "long.wav"), tone(70.0, seed=99), SR, subtype="PCM_16")
sf.write(os.path.join(W, "audio", "sr8k.wav"), tone(1.0, sr=8000), 8000, subtype="PCM_16")
sf.write(os.path.join(W, "audio", "stereo.wav"), np.stack([tone(1.0), tone(1.0, seed=3)], 1), SR, subtype="PCM_16")
sf.write(os.path.join(W, "audio", "short.wav"), tone(0.1), SR, subtype="PCM_16")
with open(os.path.join(W, "audio", "corrupt.wav"), "wb") as f:
    f.write(b"not a wav file at all" * 50)

HDR = ["id", "path", "transcript", "score", "speaker_id"]  # extra metadata column on purpose


def write_csv(name, rows):
    with open(os.path.join(W, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        for r in rows:
            w.writerow(r + ["spk"])
    return os.path.join(W, name)


bad_rows = [
    ["b_sr", "sr8k.wav", "this is a test", "3"],
    ["b_stereo", "stereo.wav", "this is a test", "3"],
    ["b_corrupt", "corrupt.wav", "this is a test", "3"],
    ["b_short", "short.wav", "this is a test", "3"],
    ["b_missing", "nope.wav", "this is a test", "3"],
    ["b_emptytext", "g0.wav", "   ", "3"],
    ["b_score0", "g0.wav", "this is a test", "0"],
    ["b_score6", "g0.wav", "this is a test", "6"],
    ["b_score25", "g0.wav", "this is a test", "2.5"],
    ["b_scoreabc", "g0.wav", "this is a test", "abc"],
]
good_train = [[f"g{i}", f"g{i}.wav", TEXTS[i], str(SCORES[i])] for i in range(8)]
good_val = [[f"g{i}", f"g{i}.wav", TEXTS[i], str(SCORES[i])] for i in range(8, 12)]
good_val.append(["long", "long.wav", "the long one is about many things and it keeps going", "4"])
val_bad = [["v_missing", "nope.wav", "x y", "2"], ["v_score25", "g1.wav", "x y", "2.5"]]
TRAIN_CSV = write_csv("train.csv", good_train + bad_rows)
VAL_CSV = write_csv("val.csv", good_val + val_bad)

# ------------------------------------------------------------ 1. data validation
recs, skipped = T.load_manifest(TRAIN_CSV, os.path.join(W, "audio"))
check("train manifest: 8 valid rows kept, 10 invalid skipped", len(recs) == 8 and len(skipped) == 10,
      f"valid={len(recs)} skipped={len(skipped)}")
reasons = " | ".join(r for _, _, r in skipped)
for key in ["sample rate", "channels", "unreadable", "shorter", "missing file", "empty transcript",
            "outside 1..5", "not an integer", "not numeric"]:
    check(f"reason reported: '{key}'", key in reasons)
check("file order preserved", [r["id"] for r in recs] == [f"g{i}" for i in range(8)])
vrecs, vskip = T.load_manifest(VAL_CSV, os.path.join(W, "audio"))
check("val manifest: 5 valid, 2 skipped", len(vrecs) == 5 and len(vskip) == 2)

# ------------------------------------------------------------ 2. loader: truncation, eval has no aug
MAXS = 2.0
ds_eval = T.SpokenGrammarDataset(recs + vrecs, MAXS, augment=False)
ex_long = ds_eval[[r["id"] for r in recs + vrecs].index("long")]
check("truncation to max_audio_sec", ex_long["wav"].shape[0] == int(MAXS * SR), f"len={ex_long['wav'].shape[0]}")
raw = sf.read(os.path.join(W, "audio", "g0.wav"), dtype="float32")[0][: int(MAXS * SR)]
check("eval mode applies no augmentation (equals clipped raw audio)",
      np.allclose(ds_eval[0]["wav"].numpy(), np.clip(raw, -1, 1)))

# ------------------------------------------------------------ 3. augmentation determinism / workers
ds_aug = T.SpokenGrammarDataset(recs, MAXS, augment=True, seed=7)
ds_aug.set_epoch(3)
a1, a2 = ds_aug[2]["wav"].numpy(), ds_aug[2]["wav"].numpy()
check("augmentation deterministic for same (seed, epoch, index)", np.array_equal(a1, a2))
ds_aug.set_epoch(4)
check("augmentation changes across epochs", not np.array_equal(a1, ds_aug[2]["wav"].numpy()))
ds_aug.set_epoch(3)
ref = [ds_aug[i]["wav"].numpy() for i in range(len(recs))]
w2 = list(DataLoader(ds_aug, batch_size=None, shuffle=False, num_workers=2))
same = all(np.array_equal(ref[i], w2[i]["wav"].numpy()) for i in range(len(recs)))
check("num_workers=2 yields exactly the same augmented samples as num_workers=0", same)
same_file = T.SpokenGrammarDataset(
    [dict(recs[0], id="x0"), dict(recs[0], id="x1")], MAXS, augment=True, seed=7)
same_file.set_epoch(1)
d01 = same_file[0]["wav"].numpy() - same_file[1]["wav"].numpy()
check("no repeated random draws across samples (same file, different index)", np.abs(d01).max() > 1e-4)

# gain/SNR ranges (empirical: estimate gain and SNR back from the output)
gains, snrs = [], []
x = tone(1.0, amp=0.3)
for k in range(300):
    y = T.augment_waveform(x, np.random.default_rng([1, 2, k]))
    g = float(np.dot(y, x) / np.dot(x, x))
    noise = y - g * x
    snrs.append(10 * math.log10(g * g * np.mean(x.astype(np.float64) ** 2) / np.mean(noise.astype(np.float64) ** 2)))
    gains.append(20 * math.log10(abs(g)))
gains, snrs = np.array(gains), np.array(snrs)
check("gain within +/-6 dB (estimated)", gains.min() > -6.3 and gains.max() < 6.3 and gains.min() < -4 and gains.max() > 4,
      f"range=[{gains.min():.2f},{gains.max():.2f}] dB")
check("SNR within 15..30 dB (estimated)", snrs.min() > 14.5 and snrs.max() < 30.5 and snrs.min() < 17 and snrs.max() > 28,
      f"range=[{snrs.min():.2f},{snrs.max():.2f}] dB")
sil = T.augment_waveform(np.zeros(1000, np.float32), np.random.default_rng(0))
check("digital silence stays silent (no NaN from noise scaling)", np.all(sil == 0))

# ------------------------------------------------------------ 4. model: groups, freezing, scheduler
CFG = {"audio_model": "facebook/wav2vec2-base", "text_model": "bert-base-uncased", "d": 256,
       "nhead": 4, "dropout": 0.1, "max_audio_sec": MAXS, "max_text_tokens": 128}
model = T.build_model(CFG)
frozen, trainable = T.count_params(model)
print(f"[info] frozen={frozen:,} trainable={trainable:,}")
check("encoders frozen, head trainable", frozen > 150_000_000 and trainable > 1_000_000)
enc_trainable = [n for n, p in model.named_parameters() if n.startswith(T.ENCODER_PREFIXES) and p.requires_grad]
check("no encoder parameter is trainable", len(enc_trainable) == 0)
groups = T.build_param_groups(model, 1e-4, 1e-3, 0.01)
names = [g["name"] for g in groups]
check("four parameter groups", names == ["seq_decay", "seq_nodecay", "head_decay", "head_nodecay"], str(names))
ids_in_groups = [id(p) for g in groups for p in g["params"]]
trainable_ids = [id(p) for p in model.parameters() if p.requires_grad]
check("every trainable tensor in exactly one group", sorted(ids_in_groups) == sorted(trainable_ids))
check("no-decay groups hold only 1-D tensors (bias/LN/layer-weights)",
      all(p.ndim <= 1 for g in groups if g["name"].endswith("nodecay") for p in g["params"]))
check("decay groups hold only >=2-D tensors",
      all(p.ndim >= 2 for g in groups if g["name"].endswith("_decay") and not g["name"].endswith("nodecay") for p in g["params"]))
lw = [n for n, p in model.named_parameters() if n.endswith("layer_w")]
check("layer-weight scalars in head_nodecay at lr_head",
      len(lw) == 2 and all(id(dict(model.named_parameters())[n]) in [id(p) for p in groups[3]["params"]] for n in lw))
opt = torch.optim.AdamW(groups)
for g in opt.param_groups:
    print(f"[info]   {g['name']}: lr={g['lr']} wd={g['weight_decay']} tensors={len(g['params'])}")
check("AdamW lr/wd per group", [g["lr"] for g in opt.param_groups] == [1e-4, 1e-4, 1e-3, 1e-3]
      and [g["weight_decay"] for g in opt.param_groups] == [0.01, 0.0, 0.01, 0.0])

dummy = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
sch = T.make_scheduler(dummy, warmup_steps=10, total_steps=100)
lrs = []
for _ in range(100):
    lrs.append(dummy.param_groups[0]["lr"])
    dummy.step()
    sch.step()
check("warmup rises linearly to base lr", abs(lrs[0] - 0.1) < 1e-9 and abs(lrs[9] - 1.0) < 1e-9)
check("cosine decay after warmup is monotone and ends near 0",
      all(lrs[i + 1] <= lrs[i] + 1e-12 for i in range(10, 99)) and lrs[-1] < 0.01, f"last={lrs[-1]:.5f}")

# ------------------------------------------------------------ 5. forward: range, gates, masking
model.eval()
coll = T.Collator(T.AutoTokenizer.from_pretrained(CFG["text_model"]), 128)
items = [ds_eval[i] for i in range(len(ds_eval))]
item_short = items[0]  # 1.0 s clip, short transcript
item_long = items[len(recs) - 1]  # batch partner: longer audio and longer transcript
with torch.no_grad():
    b_alone = coll([item_short])
    p_alone, g_alone = model(b_alone["wavs"], b_alone["input_ids"], b_alone["attention_mask"])
    b_pair = coll([item_short, item_long])
    p_pair, _ = model(b_pair["wavs"], b_pair["input_ids"], b_pair["attention_mask"])
check("padding invariance: prediction identical alone vs. padded in a batch",
      abs(float(p_alone[0]) - float(p_pair[0])) < 1e-4, f"alone={float(p_alone[0]):.6f} batch={float(p_pair[0]):.6f}")
check("gate weights sum to 1 across the 3 sources for every dimension",
      torch.allclose(g_alone.sum(1), torch.ones_like(g_alone.sum(1)), atol=1e-5))
with torch.no_grad():
    for p in model.head.parameters():
        p.mul_(1000.0)  # force extreme pre-activations
    bx = coll(items[:6])
    pout, _ = model(bx["wavs"], bx["input_ids"], bx["attention_mask"])
check("predictions stay within [1, 5] even with extreme logits",
      bool(torch.isfinite(pout).all()) and float(pout.min()) >= 1.0 and float(pout.max()) <= 5.0,
      f"range=[{float(pout.min()):.4f},{float(pout.max()):.4f}]")
model = T.build_model(CFG)  # fresh model for the rest

# ------------------------------------------------------------ 6. gradients flow where expected
model.train()
bt = coll(items[:3])
pred, _ = model(bt["wavs"], bt["input_ids"], bt["attention_mask"])
loss = torch.nn.functional.mse_loss(pred, bt["scores"])
loss.backward()
check("frozen encoders receive no gradient", all(p.grad is None for n, p in model.named_parameters() if n.startswith(T.ENCODER_PREFIXES)))
check("layer-weight scalars receive gradient",
      all(p.grad is not None and torch.isfinite(p.grad).all() for n, p in model.named_parameters() if n.endswith("layer_w")))
check("gate and head receive gradient",
      all(p.grad is not None for n, p in model.named_parameters() if n.startswith(("fusion.", "head."))))
model.eval()

# ------------------------------------------------------------ 7. metrics
pr = np.array([1.0, 2.0, 3.5, 4.0, 2.2])
tg = np.array([1.0, 2.5, 3.0, 4.5, 2.0])
check("pearson matches numpy", abs(T.pearson_r(pr, tg) - np.corrcoef(pr, tg)[0, 1]) < 1e-9)
check("rmse matches manual formula", abs(T.rmse(pr, tg) - math.sqrt(np.mean((pr - tg) ** 2))) < 1e-12)
check("constant predictions give NaN Pearson (not a crash)", math.isnan(T.pearson_r(np.ones(4), tg[:4])))

# ------------------------------------------------------------ 8. checkpoint round trip
ck_path = os.path.join(W, "ck", "roundtrip.pt")
config_ck = dict(CFG)
T.save_checkpoint(ck_path, model, config_ck, {"epoch": 1, "val_pearson": 0.0, "val_rmse": 0.0, "seed": 0})
ck = torch.load(ck_path, map_location="cpu", weights_only=True)
check("checkpoint excludes frozen encoder weights",
      not any(k.startswith(T.ENCODER_PREFIXES) for k in ck["model_state"]))
model2 = T.load_checkpoint_into(T.build_model(config_ck), ck).eval()  # eval: no dropout
with torch.no_grad():
    o1, _ = model(bt["wavs"], bt["input_ids"], bt["attention_mask"])
    o2, _ = model2(bt["wavs"], bt["input_ids"], bt["attention_mask"])
check("checkpoint round trip reproduces predictions", torch.allclose(o1, o2, atol=1e-6),
      f"max|diff|={float((o1 - o2).abs().max()):.2e}")

# ------------------------------------------------------------ 9. end-to-end train.py then test.py
ENV = dict(os.environ)
here = os.getcwd()
common = ["--audio_root", os.path.join(W, "audio"), "--max_audio_sec", str(MAXS),
          "--batch_size", "4", "--num_workers", "2", "--seed", "42"]
tr = subprocess.run([sys.executable, "train.py", "--train_csv", TRAIN_CSV, "--val_csv", VAL_CSV,
                     "--epochs", "2", "--ckpt", os.path.join(W, "ck", "best.pt")] + common,
                    capture_output=True, text=True, cwd=here, env=ENV)
print(tr.stdout)
if tr.returncode != 0:
    print(tr.stderr[-3000:])
check("train.py exits 0", tr.returncode == 0)
check("train.py prints 4 parameter groups",
      all(f"[optim]   {n}" in tr.stdout for n in ["seq_decay", "seq_nodecay", "head_decay", "head_nodecay"]))
check("train.py prints epoch lines with three loss terms, grad norm, Pearson, RMSE",
      all(s in tr.stdout for s in ["train L1", "MSE", "total", "grad_norm", "val Pearson", "RMSE"]))
best_line = [l for l in tr.stdout.splitlines() if l.startswith("done.")]
ck_line = [l for l in tr.stdout.splitlines() if "[ckpt] saved" in l]
check("checkpoint saved", os.path.exists(os.path.join(W, "ck", "best.pt")) and len(ck_line) >= 1)
epoch2 = [l for l in tr.stdout.splitlines() if l.startswith("epoch 2/2")][0]
train_val_r = float(epoch2.split("val Pearson ")[1].split()[0])
tst = subprocess.run([sys.executable, "test.py", "--ckpt", os.path.join(W, "ck", "best.pt"),
                      "--csv", VAL_CSV, "--audio_root", os.path.join(W, "audio"),
                      "--out_csv", os.path.join(W, "preds.csv")],
                     capture_output=True, text=True, cwd=here, env=ENV)
print(tst.stdout)
if tst.returncode != 0:
    print(tst.stderr[-3000:])
check("test.py exits 0", tst.returncode == 0)
tline = [l for l in tst.stdout.splitlines() if l.startswith("[test] n=")][0]
test_r = float(tline.split("Pearson r=")[1].split()[0])
check("test.py metrics equal train.py's last-epoch validation (same model, same data)",
      abs(test_r - train_val_r) < 1e-3, f"train={train_val_r} test={test_r}")
with open(os.path.join(W, "preds.csv")) as f:
    prow = list(csv.DictReader(f))
check("preds.csv: header id,true_score,pred_score; original file order; valid rows only",
      [r["id"] for r in prow] == [r["id"] for r in vrecs] and list(prow[0].keys()) == ["id", "true_score", "pred_score"],
      str([r["id"] for r in prow]))
check("preds.csv true scores match manifest",
      [int(r["true_score"]) for r in prow] == [int(r["score"]) for r in vrecs])
check("preds.csv predictions in [1, 5]", all(1.0 <= float(r["pred_score"]) <= 5.0 for r in prow))

# ------------------------------------------------------------ summary
n_ok = sum(ok for _, ok in RESULTS)
print(f"\n== {n_ok}/{len(RESULTS)} checks passed ==")
for name, ok in RESULTS:
    if not ok:
        print("FAILED:", name)
sys.exit(0 if n_ok == len(RESULTS) else 1)
