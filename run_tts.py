#!/usr/bin/env python3
"""TTSモジュール単体起動スクリプト"""
import argparse
from modules.tts_engine import TTSEngine

def main():
    parser = argparse.ArgumentParser(description="TTS Engine standalone")
    parser.add_argument("--text", default="おはよう、お兄ちゃん。今日は何するの？")
    parser.add_argument("--backend", default="edge")
    parser.add_argument("--out", default="/tmp/tts_output.wav")
    args = parser.parse_args()

    engine = TTSEngine(backend=args.backend)
    path = engine.speak(args.text, args.out)
    print(f"[TTS] Saved to {path}")

if __name__ == "__main__":
    main()
