#!/usr/bin/env python3
"""STTモジュール単体起動スクリプト"""
import argparse
from modules.stt_engine import STTEngine

def main():
    parser = argparse.ArgumentParser(description="STT Engine standalone")
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audio", help="Audio file to transcribe")
    args = parser.parse_args()

    engine = STTEngine(model_size=args.model, device=args.device)
    if args.audio:
        text = engine.transcribe_file(args.audio)
        print("[STT]", text)
    else:
        print("[STT] Ready. Use --audio <file> to transcribe.")

if __name__ == "__main__":
    main()
