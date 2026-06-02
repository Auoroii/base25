# NCDRC-WavLM for Noisy SER

This repository trains speech emotion recognition models under noisy conditions with PyTorch and HuggingFace Transformers. The main method is NCDRC-WavLM: Noise-Conditioned Dynamic Representation Calibration on a raw-only WavLM student.

`raw waveform -> WavLM -> masked pooling -> classifier`

The teacher receives the clean waveform. The student receives the noisy waveform. Multi-level KD aligns student hidden states and logits to the clean teacher while the SER classifier is trained with cross entropy.

## Method

- Backbone: `microsoft/wavlm-base-plus` by default.
- Teacher: clean waveform SER model.
- Student: noisy/raw waveform WavLM SER model.
- KD: clean teacher logits plus hidden states supervise the noisy student.
- RawConditionEstimator: predicts noise-aware condition cues from raw noisy WavLM frame representations.
- Dynamic layer-wise KD: uses sample-level layer weights to calibrate noisy student representations toward clean teacher representations.
- Feature KD: `norm_mse_cosine` by default, with configurable fixed priors and dynamic layer weights.
- Optional auxiliary condition supervision: SNR classification and noise-type classification from RawConditionEstimator.

The project intentionally has no enhancement branch, no ASR text branch, no multi-teacher setup, no dual-path raw/enhanced fusion, and no oracle condition path.

## Environment

- Python >= 3.10
- Dependencies in `requirements.txt`

## Label Mapping

Four emotion classes are used, with `exc` merged into `hap`:

- `0 = ang`
- `1 = neu`
- `2 = sad`
- `3 = hap`

## Data

Build IEMOCAP metadata:

```bash
python tools/build_iemocap_metadata.py \
  --iemocap_root E:/IEMOCAP_full_release \
  --output_csv data/metadata.csv
```

Build RAVDESS metadata:

```bash
python tools/build_ravdess_metadata.py \
  --ravdess_root E:/RAVDESS \
  --output_csv data/ravdess_metadata.csv
```

RAVDESS maps `05 -> ang`, `01/02 -> neu`, `04 -> sad`, and `03 -> hap`.

Prepare `noise_root/` with long noise WAVs whose filenames include noise type keywords such as `babble`, `f16`, `factory`, `hf`, and `volvo`.

## Training

Teacher:

```bash
python train_teacher.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --output_dir exp/fold_Ses01F/teacher
```

Student:

```bash
python train_student_mlkd.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --teacher_ckpt exp/fold_Ses01F/teacher/best_teacher.pt \
  --output_dir exp/fold_Ses01F/student \
  --max-epochs 60 \
  --scheduler cosine \
  --warmup-epochs 5 \
  --warmup-start-lr 5e-6 \
  --lr 5e-5 \
  --min-lr 5e-6 \
  --early-stop-patience 12 \
  --monitor full_mean_UA \
  --full-val-every 5 \
  --grad-clip 1.0 \
  --loss-schedule staged \
  --use-raw-condition-estimator \
  --lambda-dyn-kd 0.3 \
  --lambda-cond 0.02 \
  --save-best-full \
  --save-best-proxy
```

NCDRC-specific CLI knobs:

```bash
python train_student_mlkd.py ... \
  --use-raw-condition-estimator \
  --raw-condition-dim 64 \
  --dynamic-kd-prior high_layer_focus \
  --dynamic-kd-temperature 3.0 \
  --dynamic-kd-max-mix 0.6 \
  --dynamic-kd-warmup-epochs 10 \
  --dynamic-kd-transition-epochs 20 \
  --raw-condition-detach \
  --lambda-dyn-kd 0.3 \
  --lambda-cond 0.02
```

## Layer-aware NCERA

Layer-aware Noise-Conditioned Emotion Representation Adapter (LA-NCERA) is a structure-level extension of NCDRC-WavLM. The RawConditionEstimator no longer only controls dynamic KD loss: its `cond_feat` directly modulates selected WavLM hidden states with lightweight residual adapters, then dynamically fuses the calibrated layer representations before classification.

LA-NCERA is disabled by default. Enable it with `--use-layer-aware-nc-adapter`. It remains a raw noisy waveform-only method: no enhancement, no ASR text, no oracle condition path, and no multi-teacher training.

Example:

```bash
python train_student_mlkd.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --teacher_ckpt exp/fold_Ses01F/teacher/best_teacher.pt \
  --output_dir exp/fold_Ses01F/la_ncera \
  --max-epochs 60 \
  --scheduler cosine \
  --warmup-epochs 5 \
  --warmup-start-lr 5e-6 \
  --lr 5e-5 \
  --min-lr 5e-6 \
  --early-stop-patience 12 \
  --monitor full_mean_UA \
  --full-val-every 5 \
  --grad-clip 1.0 \
  --loss-schedule staged \
  --use-raw-condition-estimator \
  --use-aux-snr \
  --use-aux-noise \
  --raw-condition-dim 64 \
  --raw-condition-layers last \
  --raw-condition-detach \
  --dynamic-kd-prior high_layer_focus \
  --dynamic-kd-temperature 3.0 \
  --dynamic-kd-max-mix 0.6 \
  --dynamic-kd-warmup-epochs 10 \
  --dynamic-kd-transition-epochs 20 \
  --lambda-dyn-kd 0.3 \
  --lambda-cond 0.02 \
  --use-layer-aware-nc-adapter \
  --nc-adapter-layers 4,8,12 \
  --nc-adapter-bottleneck 128 \
  --nc-adapter-residual-scale 1.0 \
  --nc-adapter-dropout 0.1 \
  --nc-adapter-fusion-temperature 1.0 \
  --lambda-adapter-reg 0.001 \
  --save-best-full \
  --save-best-proxy
```

The same setup is also available through `configs/la_ncera.yaml`.

Suggested ablations:

- A0 raw WavLM
- A1 fixed MLKD
- A2 dynamic KD only
- A3 pooled-level condition FiLM
- A4 frame/layer-aware NCERA without calibrated KD
- A5 LA-NCERA full

Resume:

```bash
python train_student_mlkd.py ... --resume last
python train_student_mlkd.py ... --resume best_full
python train_student_mlkd.py ... --resume best_proxy
python train_student_mlkd.py ... --resume exp/fold_Ses01F/student/last.pt
```

## Evaluation

All noisy conditions:

```bash
python evaluate.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --model_type student \
  --checkpoint exp/fold_Ses01F/student/best_full.pt \
  --all_conditions
```

Clean or one noisy condition:

```bash
python evaluate.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --model_type student \
  --checkpoint exp/fold_Ses01F/student/best_full.pt

python evaluate.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --model_type student \
  --checkpoint exp/fold_Ses01F/student/best_full.pt \
  --noise_type babble \
  --snr_db 10
```

UA is unweighted accuracy, computed as mean per-class recall from the confusion matrix.

## RAVDESS

```bash
python train_teacher.py \
  --config configs/ravdess.yaml \
  --output_dir exp_ravdess/teacher

python train_student_mlkd.py \
  --config configs/ravdess.yaml \
  --teacher_ckpt exp_ravdess/teacher/best_teacher.pt \
  --output_dir exp_ravdess/student

python evaluate.py \
  --config configs/ravdess.yaml \
  --model_type student \
  --checkpoint exp_ravdess/student/best_full.pt \
  --all_conditions
```

## Full LOSO

```bash
python run_loso.py --config configs/default.yaml
```

Outputs:

- `exp/loso_results.csv`
- `exp/loso_summary.csv`

## Checkpoints

- Teacher: `best_teacher.pt`
- Student: `last.pt`, `best_proxy.pt`, `best_full.pt`, and `best_student.pt`

Checkpoints store `model_state`, `model_config`, and `model_meta` for reproducibility and reevaluation.
