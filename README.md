# Spoken Grammar Scorer

PyTorch pipeline that predicts a 1-5 grammar score from a 16 kHz mono wav and its transcript.

- `train.py`: data pipeline, model, losses, optimiser, scheduler, training loop, checkpointing.
- `test.py`: loads a checkpoint, prints metrics, writes `preds.csv`. Its model and data code is identical to `train.py`'s (the shared section is copied verbatim).
- `verify.py`: verification suite (see "Verification" below).

## Usage

```bash
# manifests: CSV with columns id,path,transcript,score (extra columns are ignored)
python train.py --train_csv train.csv --val_csv val.csv --audio_root audio/ \
    --epochs 3 --batch_size 8 --max_audio_sec 30 --w_l1 0.5 --w_mse 1.0 \
    --lr_seq 1e-4 --lr_head 1e-3 --num_workers 2 --seed 42 --ckpt checkpoints/best.pt

python test.py --ckpt checkpoints/best.pt --csv test.csv --audio_root audio/ --out_csv preds.csv
```

Encoders are `facebook/wav2vec2-base` and `bert-base-uncased`, downloaded by name. Only the trainable weights are stored in the checkpoint.

## Design

| Part | Choice |
|---|---|
| Audio encoder | wav2vec2-base, frozen. Learnable softmax-weighted sum over all 13 hidden layers, then Linear to d, one TransformerEncoderLayer (4 heads, key-padding mask), masked attention pooling → `a`. Frame sequence kept. |
| Text encoder | bert-base-uncased, frozen. Softmax-weighted sum over 13 layers, Linear to d, BiGRU on packed sequences (padding affects neither direction), concat of masked mean and max, Linear → `t`. Token sequence kept. |
| Cross-modal | Text tokens query audio frames (audio key-padding mask), residual + LayerNorm, masked mean → `c`. |
| Fusion | Gate logits for each source and dimension from `[a;t;c]`, softmax across the 3 sources, weighted sum. |
| Output | `score = 1 + 4·sigmoid(z)`, so predictions are always in [1, 5]. |
| Wav handling | Each clip is encoded alone, not zero-padded in a batch. wav2vec2-base uses group norm in its conv front-end, so padding would leak into real frames. |
| Loss | `w_l1·L1 + w_mse·MSE`, defaults 0.5 / 1.0. MSE is the scale of the RMSE metric; L1 at half weight adds robustness to noisy labels. |
| LRs | Sequence layers 1e-4, gate / layer-weight scalars / head 1e-3. Sequence layers are randomly initialised, so the suggested 1e-5 barely moves in a few epochs. |
| Optimiser | AdamW, four groups: {seq, head} × {decay 0.01, no decay}. No-decay = 1-D tensors (biases, LayerNorm, layer-weight scalars). Printed at start. |
| Schedule | Linear warmup (10% of steps) then cosine decay to 0, stepped per optimiser step. |
| Augmentation | Train only. Gain U(−6, 6) dB, then Gaussian noise at SNR U(15, 30) dB. Each sample gets an RNG keyed on `(seed, epoch, index)`, so workers never share draws, results don't depend on `num_workers`, and a fixed seed reproduces a run. |
| Pre-processing | Truncate to `--max_audio_sec` (read only those frames), then clip to [−1, 1]. No per-utterance normalisation, which would undo the gain augmentation. |
| Invalid rows | Skipped and reported by reason: missing file, unreadable audio, sample rate ≠ 16 kHz, non-mono, clip < 0.2 s, empty transcript, score not an integer / not numeric / outside 1..5. |
| Metrics | Pearson and RMSE over all validation predictions. Pearson is NaN (not a crash) for constant predictions. |
| Checkpoint | Saved when validation Pearson improves. |

## Verification

`verify.py` runs on a Colab CPU runtime (torch 2.14 CPU, transformers 5.24) with the real pretrained weights. It builds synthetic audio and manifests that include 10 invalid train rows and 2 invalid val rows.

Final run: **51/51 checks passed**. Highlights:

```
[data] train: 8 valid rows, 10 skipped   (each invalid reason reported)
[data] val: 5 valid rows, 2 skipped
[model] frozen params: 203,853,952  trainable params: 2,531,868
[optim]   seq_decay     lr=1.0e-04 weight_decay=0.01 tensors=14 params=1,868,032
[optim]   seq_nodecay   lr=1.0e-04 weight_decay=0.0 tensors=20 params=7,169
[optim]   head_decay    lr=1.0e-03 weight_decay=0.01 tensors=3 params=655,616
[optim]   head_nodecay  lr=1.0e-03 weight_decay=0.0 tensors=5 params=1,051
[PASS] padding invariance: prediction identical alone vs. padded in a batch
[PASS] num_workers=2 yields exactly the same augmented samples as num_workers=0
[PASS] gain within +/-6 dB (estimated) -- range=[-5.95,5.92] dB
[PASS] SNR within 15..30 dB (estimated) -- range=[14.93,30.00] dB
[PASS] predictions stay within [1, 5] even with extreme logits
[PASS] checkpoint round trip reproduces predictions -- max|diff|=0.00e+00
[PASS] test.py metrics equal train.py's last-epoch validation -- train=-0.6585 test=-0.6585
[PASS] preds.csv: original file order; valid rows only -- ['g8', 'g9', 'g10', 'g11', 'long']
== 51/51 checks passed ==
```

**Caveat:** the verification data is synthetic and tiny (8 train clips), so the 2-epoch run's validation Pearson (−0.66) says nothing about model quality. It only shows that the pipeline runs end to end and that `test.py` reproduces `train.py`'s validation numbers exactly. A real score needs the actual dataset and more epochs.

## Known limitations

- Audio is encoded one clip at a time on CPU, which is slower than batching (acceptable for a few epochs).
- Gain augmentation has little effect on wav2vec2-base because its first group-norm layer is largely invariant to amplitude scale.
