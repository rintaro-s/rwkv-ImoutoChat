#!/usr/bin/env python3
"""LLMモジュール単体起動スクリプト"""
import argparse
from modules.llm_engine import StreamingRWKV

def main():
    parser = argparse.ArgumentParser(description="LLM Engine standalone")
    parser.add_argument("--model", required=True, help="Path to RWKV-7 .pth")
    parser.add_argument("--strategy", default="cuda fp16")
    args = parser.parse_args()

    engine = StreamingRWKV(args.model, strategy=args.strategy)
    engine.start()
    print("[LLM] Started. Type 'quit' to exit.")
    try:
        while True:
            text = input("> ").strip()
            if text.lower() == "quit":
                break
            if text.lower() == "reset":
                engine._reset_context()
                print("[LLM] Context reset.")
                continue
            if not text:
                continue
            engine.inject_user_text(text, end_of_turn=True)
            parts = []
            while engine.generating:
                result = engine.generate_step()
                if result:
                    parts.append(result)
                    print(result, end="", flush=True)
            if parts:
                print()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        print("\n[LLM] Stopped.")

if __name__ == "__main__":
    main()
