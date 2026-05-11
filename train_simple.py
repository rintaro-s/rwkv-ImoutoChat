#!/usr/bin/env python3
"""
簡易RWKV-7 Fine-tuning（最終層 + head + emb）
rwkv pipパッケージを直接使用。JIT無効推奨。
"""
import os
import sys
import argparse
from pathlib import Path

os.environ["RWKV_V7_ON"] = "1"
os.environ["RWKV_JIT_ON"] = "0"

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from rwkv.model import RWKV
from rwkv.utils import PIPELINE


class SimpleTrainer:
    def __init__(self, model_path: str, lr: float = 1e-4, device: str = "cuda"):
        self.device = device
        print(f"[FT] Loading model from {model_path} ...")
        self.model = RWKV(model=model_path, strategy=f"{device} fp16")
        self.pipeline = PIPELINE(self.model, "rwkv_vocab_v20230424")

        trainable = []
        frozen = []
        for name, p in self.model.named_parameters():
            # 最終層・head・emb を学習
            if any(k in name for k in ["ln_out", "head.weight"]):
                p.requires_grad = True
                trainable.append(name)
            elif "blocks." in name:
                block_id = int(name.split(".")[1])
                if block_id >= 30:  # 最後の2層（30,31）
                    p.requires_grad = True
                    trainable.append(name)
                else:
                    p.requires_grad = False
                    frozen.append(name)
            else:
                p.requires_grad = False
                frozen.append(name)

        print(f"[FT] Trainable: {len(trainable)} / Total: {len(trainable)+len(frozen)}")
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = AdamW(params, lr=lr)
        self.scaler = GradScaler()

    def train_on_text(self, text: str) -> float:
        tokens = self.pipeline.encode(text)
        if len(tokens) < 2:
            return 0.0

        state = None
        total_loss = 0.0
        self.optimizer.zero_grad()

        for i in range(len(tokens) - 1):
            with autocast(dtype=torch.float16):
                out, state = self.model.forward([tokens[i]], state)
                target = torch.tensor([tokens[i + 1]], device=out.device)
                loss = F.cross_entropy(out.unsqueeze(0), target)
            self.scaler.scale(loss).backward()
            total_loss += loss.item()

        self.scaler.step(self.optimizer)
        self.scaler.update()
        return total_loss / (len(tokens) - 1)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # 全state_dictではなく、trainableなパラメータのみ保存（差分マージ用）
        state = {k: v for k, v in self.model.state_dict().items() if v.requires_grad}
        torch.save(state, path)
        print(f"[FT] Saved trainable weights -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to base .pth (no ext)")
    parser.add_argument("--data", default="data/mirai_stream.txt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="out/mirai_simple_ft.pth")
    args = parser.parse_args()

    trainer = SimpleTrainer(args.model, lr=args.lr)

    with open(args.data, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    print(f"[FT] Loaded {len(lines)} samples from {args.data}")

    for epoch in range(args.epochs):
        losses = []
        for line in lines:
            loss = trainer.train_on_text(line)
            losses.append(loss)
        avg = sum(losses) / len(losses)
        print(f"  Epoch {epoch+1:02d}/{args.epochs}  avg_loss={avg:.4f}")

    trainer.save(args.out)
    print("[FT] Done.")


if __name__ == "__main__":
    main()
