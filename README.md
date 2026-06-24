# Wav2Vec2 CTC Fine-Tuning with Regularization

XAI 509 course project. We fine-tune `facebook/wav2vec2-base` with the CTC loss
on a 1-hour LibriSpeech subset and compare two ways of fighting over-confidence —
Maximum Entropy and Label Smoothing — against a plain CTC baseline.

## Results

WER (%) at each method's best operating point:

| Method | test-clean | test-other |
| :----- | :--------: | :--------: |
| Baseline (CTC only) | 21.16 | 30.17 |
| Maximum Entropy (λ=0.15) | 19.88 | 28.63 |
| Label Smoothing (α=0.10) | **19.51** | **28.30** |

Both regularizers help; Label Smoothing at α=0.10 is the best on both splits.
Full sweeps:

| α (LS) | clean | other |   | λ (MaxEnt) | clean | other |
| :----: | :---: | :---: | - | :--------: | :---: | :---: |
| 0.01 | 20.90 | 30.15 |   | 0.01 | 20.60 | 29.67 |
| 0.03 | 20.71 | 29.98 |   | 0.03 | 20.79 | 29.65 |
| 0.05 | 21.43 | 30.09 |   | 0.05 | 21.21 | 30.46 |
| 0.07 | 20.91 | 29.75 |   | 0.07 | 20.93 | 29.80 |
| 0.10 | **19.51** | **28.30** |   | 0.10 | 19.93 | 28.80 |
| 0.15 | 20.16 | 29.39 |   | 0.15 | **19.88** | 28.63 |
| 0.20 | 20.69 | 29.43 |   | 0.20 | 20.09 | **28.60** |

## Files

```
sample_util.py                        # WebDataset loading + audio/text preprocessing
evaluate_wer.py                       # WER computation
wav2vec_finetuning_without_ME.py      # baseline (CTC only)
wav2vec_finetuning.py                 # + Maximum Entropy
wav2vec_finetuning_label_smoothing.py # + Label Smoothing
wav2vec_inference.py                  # inference + WER
run_experiments.sh                    # sweep runner
results/                              # WER text logs
```

`dataset/` and `models/` are not in git.

## Setup

```bash
conda create --name sr python=3.10
conda activate sr
pip install torch torchaudio
pip install "transformers[torch]" datasets webdataset soundfile evaluate jiwer
```

## Run

```bash
# baseline
python ./wav2vec_finetuning_without_ME.py

# maximum entropy (lambda via env)
ENTROPY_WEIGHT=0.15 python ./wav2vec_finetuning.py

# label smoothing (alpha via env)
LABEL_SMOOTHING=0.10 python ./wav2vec_finetuning_label_smoothing.py

# inference + WER on test-clean / test-other
MODEL_DIR=./models/wav2vec2_label_smoothing_0p1 python ./wav2vec_inference.py
```

Each run is 2000 steps, lr 1e-4, warmup 500, batch 16 × grad_accum 2, fp16, with
the CNN feature encoder frozen (~35 min on an RTX 3090).

## Method

On top of the standard CTC loss:

```
Maximum Entropy:  loss = CTC - λ·H(p),          H(p) = -Σ p log p
Label Smoothing:  loss = (1-α)·CTC + α·LS(p),   LS(p) = -(1/V) Σ log p
```

Both flatten the per-frame output distribution. MaxEnt weights the penalty by the
predicted probability; Label Smoothing weights every token equally (≈ KL(uniform‖p)).
