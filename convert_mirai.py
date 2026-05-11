#!/usr/bin/env python3
"""
mirai.json -> RWKV-7 fine-tuning text format converter
Supports multiple output formats.
"""
import json
import argparse
from pathlib import Path


def convert_to_plaintext(data: list, user_name: str = "兄", bot_name: str = "みらい") -> str:
    """Standard User/Assistant plaintext format."""
    lines = []
    for item in data:
        for turn in item["exchange"]:
            speaker = "User" if turn["speaker"] == user_name else "Assistant"
            lines.append(f"{speaker}: {turn['text']}")
        lines.append("")
    return "\n".join(lines)


def convert_to_stream_tags(data: list, user_name: str = "兄", bot_name: str = "みらい") -> str:
    """
    Stream format with <1>, <2>, <3>... tags.
    Odd numbers = User, Even numbers = Assistant.
    All turns concatenated into one continuous text per conversation.
    """
    chunks = []
    for item in data:
        tag = 1
        buf = []
        for turn in item["exchange"]:
            buf.append(f"<{tag}>{turn['text']}")
            tag += 1
        chunks.append("".join(buf))
    return "\n\n".join(chunks)


def convert_to_rwkv_peft_txt(data: list, user_name: str = "兄", bot_name: str = "みらい") -> str:
    """
    RWKV-PEFT compatible plain text.
    Uses \n\n as conversation separator and standard User/Assistant prefixes.
    """
    blocks = []
    for item in data:
        lines = []
        for turn in item["exchange"]:
            speaker = "User" if turn["speaker"] == user_name else "Assistant"
            lines.append(f"{speaker}: {turn['text']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def convert_to_jsonl(data: list, out_path: Path, user_name: str = "兄", bot_name: str = "みらい"):
    """JSONL format for generic LM training."""
    with open(out_path, "w", encoding="utf-8") as f:
        for item in data:
            turns = []
            for turn in item["exchange"]:
                speaker = "user" if turn["speaker"] == user_name else "assistant"
                turns.append({"role": speaker, "content": turn["text"]})
            f.write(json.dumps({"messages": turns}, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="mirai.json")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--format", choices=["plain", "stream", "rwkv", "jsonl"], default="stream")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        payload = json.load(f)

    data = payload["data"]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.format == "plain":
        text = convert_to_plaintext(data)
        out_path = out_dir / "mirai_plain.txt"
        out_path.write_text(text, encoding="utf-8")
    elif args.format == "stream":
        text = convert_to_stream_tags(data)
        out_path = out_dir / "mirai_stream.txt"
        out_path.write_text(text, encoding="utf-8")
    elif args.format == "rwkv":
        text = convert_to_rwkv_peft_txt(data)
        out_path = out_dir / "mirai_rwkv.txt"
        out_path.write_text(text, encoding="utf-8")
    elif args.format == "jsonl":
        out_path = out_dir / "mirai.jsonl"
        convert_to_jsonl(data, out_path)

    print(f"[OK] Converted {len(data)} conversations -> {out_path}")
    print(f"     Output size: {out_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
