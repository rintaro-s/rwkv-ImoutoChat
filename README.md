# ImoutoChat ♡ 常時ストリーミング妹チャット

RWKV-7 を使った「常時頭を動かす」AIチャットアプリ。従来の「入力→処理→出力」ではなく、隠れ状態(state)を常に保持し、ユーザーの入力を随時注入して連続的に応答します。

## 特徴

- **常時ストリーミング**: RWKV-7 の stateful 性質を活かし、モデルを常時動かし続ける
- **随時応答**: ユーザーの入力途中から自然に補完・応答
- **エナジー変数**: 連続発話を抑制し、自然な会話ペースを実現
- **プロアクティブ**: 無入力時に自分から話しかける
- **音声対応**: faster-whisper (STT) + edge-tts / sherpa-onnx (TTS)
- **モジュール化**: LLM / STT / TTS を別々に起動可能

## ファイル構成

```
├── app.py                 # 統合Gradio UI
├── run_all.py             # 統合起動
├── run_llm.py             # LLM単体起動
├── run_stt.py             # STT単体起動
├── run_tts.py             # TTS単体起動
├── modules/
│   ├── llm_engine.py      # 常時ストリーミングRWKV-7エンジン
│   ├── stt_engine.py      # faster-whisperラッパ
│   └── tts_engine.py      # edge-tts / sherpa-onnxラッパ
├── mirai.json             # 妹口調学習データ
├── convert_mirai.py       # データ変換スクリプト
├── train_lora.sh          # RWKV-PEFT LoRA学習スクリプト
├── train_simple.py        # 簡易FTスクリプト（最終層のみ）
├── FT_SETUP.md            # ファインチューニング手順
└── requirements.txt
```

## セットアップ

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 使い方

### 統合起動

```bash
python app.py --port 7860
```

ブラウザで `http://localhost:7860` を開く。

### モジュール別起動

```bash
# LLMのみ
python run_llm.py --model models/rwkv7-g1f-2.9b-20260420-ctx8192

# STTのみ
python run_stt.py --audio sample.wav

# TTSのみ
python run_tts.py --text "おはよう、お兄ちゃん"
```

## ファインチューニング

`mirai.json`（197件の妹口調会話データ）を使ってFTします。

詳細は `FT_SETUP.md` を参照。

```bash
# データ変換
python convert_mirai.py --format jsonl

# LoRA学習（RWKV-PEFT）
./train_lora.sh
```

## アーキテクチャ

```
[ユーザー入力] → [トークン化] → [RWKV state 注入]
                                    ↓
[出力表示] ← [文の区切り検出] ← [トークン生成]
```

- `StreamingRWKV` が `state` を常に保持
- `inject_user_text()` で差分入力
- `generate_step()` で1トークンずつ生成
- エナジーが低いと短い応答、相槌のみ
- 25秒無入力でプロアクティブ発話

## 注意事項

- RWKV-PEFT の JIT CUDA カーネルコンパイルには `nvcc` が必要
- Python 3.14 では一部パッケージ（`kokoro` など）が未対応のため、`edge-tts` / `sherpa-onnx` を使用
- 7.2B モデルの FT には VRAM 8GB+（QLoRA時）を推奨
