#!/bin/bash
# RWKV-7 LoRA Fine-tuning script for ImoutoChat
set -e

# ============================================================
# 設定（必要に応じて編集）
# ============================================================
MODEL_PATH="${MODEL_PATH:-/home/s-rin/.cache/huggingface/hub/models--BlinkDL--rwkv7-g1/snapshots/1e5047e35dafe6ea761c9da05827161478e7c9d6/rwkv7-g1f-2.9b-20260420-ctx8192.pth}"
DATA_PREFIX="${DATA_PREFIX:-data/mirai}"
PROJ_DIR="${PROJ_DIR:-out/lora_mirai}"

# モデルサイズに応じて調整（2.9B）
N_LAYER=32
N_EMBD=2560

CTX_LEN=512
MICRO_BSZ=1
EPOCH_STEPS=50
EPOCH_COUNT=30
EPOCH_SAVE=5

LR_INIT=1e-4
LR_FINAL=1e-5

# PEFT設定
PEFT="lora"
PEFT_CONFIG='{"r":16,"lora_alpha":32,"lora_dropout":0.01}'

# 量子化: none / nf4 / int8
QUANT="nf4"

# 推論戦略: auto / deepspeed_stage_1
STRATEGY="auto"
PRECISION="bf16"

mkdir -p "$PROJ_DIR"

# ============================================================
# 実行
# ============================================================
source venv/bin/activate
python RWKV-PEFT/train.py \
  --load_model "$MODEL_PATH" \
  --proj_dir "$PROJ_DIR" \
  --data_file "$DATA_PREFIX" \
  --data_type binidx \
  --vocab_size 65536 \
  --n_layer $N_LAYER \
  --n_embd $N_EMBD \
  --ctx_len $CTX_LEN \
  --micro_bsz $MICRO_BSZ \
  --epoch_steps $EPOCH_STEPS \
  --epoch_count $EPOCH_COUNT \
  --epoch_save $EPOCH_SAVE \
  --lr_init $LR_INIT \
  --lr_final $LR_FINAL \
  --accelerator gpu \
  --precision $PRECISION \
  --devices 1 \
  --strategy $STRATEGY \
  --grad_cp 1 \
  --my_testing "x070" \
  --peft $PEFT \
  --peft_config "$PEFT_CONFIG" \
  --quant $QUANT \
  "$@"
