# RWKV-7 Fine-Tuning セットアップ手順

## 1. RWKV-PEFT の準備

```bash
git clone --depth 1 https://github.com/JL-er/RWKV-PEFT.git
cd RWKV-PEFT
pip install -r requirements.txt
```

## 2. 必要なパッチ

### 2.1 deepspeed 非依存化（オプション）
単一GPUで動作させる場合、`deepspeed` がなくても動作するようパッチを当てます。

- `rwkvt/rwkv7/model.py` の `import deepspeed` を条件付きに
- `rwkvt/lightning_train/light_rwkv.py` も同様

### 2.2 CUDA パス修正
`rwkvt/operator/rwkvop.py` 内の相対パス `cuda/...` を絶対パスに置き換えます。

## 3. データ変換

`mirai.json` → `.binidx`:

```bash
# 1. JSONL変換
python convert_mirai.py --format jsonl

# 2. textキー抽出
python -c "
import json
with open('data/mirai.jsonl') as f, open('data/mirai_text.jsonl','w') as out:
    for line in f:
        obj = json.loads(line)
        lines = []
        for msg in obj['messages']:
            role = 'User' if msg['role'] == 'user' else 'Assistant'
            lines.append(f'{role}: {msg[\"content\"]}')
        out.write(json.dumps({'text': '\n'.join(lines)}, ensure_ascii=False) + '\n')
"

# 3. binidx変換
python RWKV-PEFT/json2binidx_tool/tools/preprocess_data.py \
  --input data/mirai_text.jsonl \
  --tokenizer-type RWKVTokenizer \
  --vocab-file RWKV-PEFT/json2binidx_tool/rwkv_vocab_v20230424.txt \
  --output-prefix data/mirai \
  --append-eod
```

## 4. モデルダウンロード

```bash
huggingface-cli download BlinkDL/rwkv7-g1 \
  rwkv7-g1f-7.2b-20260414-ctx8192.pth \
  --local-dir models/
```

## 5. Fine-Tuning 実行

```bash
# 7.2Bモデルの場合（n_layer, n_embd はモデルに応じて調整）
MODEL_PATH=models/rwkv7-g1f-7.2b-20260414-ctx8192.pth \
DATA_PREFIX=data/mirai \
PROJ_DIR=out/lora_mirai \
N_LAYER=36 \
N_EMBD=4096 \
CTX_LEN=512 \
MICRO_BSZ=1 \
EPOCH_STEPS=50 \
EPOCH_COUNT=30 \
PEFT_CONFIG='{"r":16,"lora_alpha":32,"lora_dropout":0.01}' \
QUANT=nf4 \
./train_lora.sh
```

### パラメータ解説

| パラメータ | 説明 |
|-----------|------|
| `MODEL_PATH` | ベースモデルの `.pth` パス |
| `DATA_PREFIX` | `data/mirai`（`.bin` と `.idx` のプレフィックス） |
| `PROJ_DIR` | 学習結果の出力先 |
| `N_LAYER` | モデルの層数（2.9B=32, 7.2B=36） |
| `N_EMBD` | 埋め込み次元（2.9B=2560, 7.2B=4096） |
| `CTX_LEN` | コンテキスト長（短めにするとVRAM節約） |
| `MICRO_BSZ` | バッチサイズ（VRAMに応じて調整） |
| `QUANT` | `none` / `nf4` / `int8`（nf4でQLoRA） |
| `PEFT_CONFIG` | LoRAのランク(r)など |

## 6. 量子化 VRAM 目安

| モデル | fp16 | nf4 QLoRA |
|-------|------|-----------|
| 1.5B | ~4GB | ~3GB |
| 2.9B | ~7GB | ~4GB |
| 7.2B | ~16GB | ~8GB |

## 7. 学習済みモデルの使い方

RWKV-PEFTは `--proj_dir` に `.pth` ファイルを保存します。
`app.py` の「モデルパス」にその `.pth` を指定してください。
