#!/usr/bin/env python3
"""統合起動スクリプト（LLM + STT + TTS 一括起動）"""
import sys
from app import create_ui, CUSTOM_CSS

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = create_ui()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=CUSTOM_CSS,
        show_error=True,
    )
