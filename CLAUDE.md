# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

VINP (Variational Bayesian Inference with Neural speech Prior) is a PyTorch-based speech dereverberation and blind Room Impulse Response (RIR) identification framework. It combines a Variational EM (VEM) algorithm with neural network priors for joint speech enhancement and RIR estimation.

## Common Commands

### Training

```bash
# Single GPU training
torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py -c [config.toml] -p [save_dir]

# Multi-GPU training
torchrun --standalone --nnodes=1 --nproc_per_node=[num_gpus] train.py -c [config.toml] -p [save_dir]

# Resume training
torchrun ... train.py -c [config.toml] -p [save_dir] -r

# Start from pretrained checkpoint
torchrun ... train.py -c [config.toml] -p [save_dir] --start_ckpt [ckpt_path]
```

### Inference

```bash
# Enhance reverberant speech and estimate RIRs (with checkpoint averaging)
python enhance_rir_avg.py -c [config.toml] --ckpt [ckpt1,ckpt2,...] -i [input_dir] -o [output_dir] -d [gpu_id]
```

### Evaluation

```bash
# Speech quality metrics (PESQ, STOI, SRMR, DNSMOS)
bash eval/eval_all.sh -i [enhanced_speech_dir] -r [reference_dir]  # SimData
bash eval/eval_all.sh -i [enhanced_speech_dir]                      # RealData (no reference)

# ASR evaluation using Whisper
python eval/eval_ASR_REVERB_SimData.py -i [speech_dir] -m [tiny|small|medium]
python eval/eval_ASR_REVERB_RealData.py -i [speech_dir] -m [model]

# RT60 and DRR estimation from RIRs
python estimate_T60_DRR.py -i [rir_dir]

# RT60/DRR evaluation
python eval/eval_T60_or_DRR.py -o [estimated.json] -r [reference.json]
```

### Dataset Preparation

```bash
python dataset/gen_rir.py -c config/config_gen_rir.json          # Generate RIRs
python dataset/gen_fpath_txt.py -i [dir] -o [output.txt] -e wav  # Generate file lists
python dataset/gen_16kHz_ACE_RIR.py -i [ace_dir] -o [out_dir]    # Downsample ACE RIRs
```

## Architecture

### Core Pipeline

1. **VEM Algorithm** (`method/vem_rir_omit3bin_nb.py`): Variational EM implementation with E-step/M-step for probabilistic inference. Uses Channel Truncation Filters (CTF) for RIR estimation.

2. **Neural Prior Models** (two architectures):
   - **BiSpatialNet** (`model/osn/OSN_bimamba11.py`): Spatial frequency-temporal attention with Mamba SSM. Config: `config_VINP_oSpatialNet.toml`
   - **TCN-SA** (`model/TCN_SA/`): Temporal Convolutional Networks with self-attention. Config: `config_VINP_TCNSAS.toml`

3. **Training** (`train.py`): DDP-enabled with gradient accumulation, mixed precision (AMP), and EMA support.

4. **Inference** (`enhance_rir_avg.py`): Checkpoint averaging, outputs enhanced speech and estimated RIRs.

### Key Modules

- `acoustics/`: STFT, mel-spectrogram, and audio feature extraction
- `dataset/`: Data loading (`RIRDataset.py`), RIR generation, convolution utilities
- `model/lossF.py`: Loss functions (KL, JS, IS, Wasserstein)
- `trainer_inferencer/`: Training loop and inference utilities

### Configuration

TOML configs in `config/` define:
- Acoustic params: 16kHz SR, 512 FFT, 128 hop, 80 mel bands
- VEM params: CTF length 30, max 100 EM iterations
- Model architecture and training hyperparameters

## Pretrained Checkpoints

Available in `ckpt/`:
- `VINP-oSpatialNet/`: BiSpatialNet model checkpoints
- `VINP-TCNSAS/`: TCN-SA model checkpoints
