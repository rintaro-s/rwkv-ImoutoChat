#!/usr/bin/env python3
"""
常時ストリーミングRWKV-7エンジン（差分ストリーム制）
- 隠れ状態(state)を常に保持
- ユーザー入力の差分を随時stateに反映
- 入力途中から自然にリアクション（バックチャネル）を生成
- ラベルなしの自然な会話形式
"""
import os
import sys
import time
import threading
import queue
from typing import Optional

os.environ["RWKV_V7_ON"] = "1"
os.environ["RWKV_JIT_ON"] = "1"

from rwkv.model import RWKV
from rwkv.utils import PIPELINE


class StreamingRWKV:
    SYSTEM_PROMPT = (
        "以下は、お兄ちゃんと妹のみらいの自然な会話です。\n"
        "みらいは14歳の中学生で、お兄ちゃんのことをとても気にかけています。\n"
        "口調は親しみやすく、たまに甘えたり、からかったりします。\n"
        "短くて自然な返事を心がけ、お兄ちゃんの話を遮らないように配慮します。\n"
        "会話には「みらい:」や「Assistant:」などのラベルを付けないでください。\n\n"
    )

    # ラベル除去用
    BAD_LABELS = ["User:", "Assistant:", "みらい:", "お兄ちゃん:", "User", "Assistant", "みらい", "お兄ちゃん"]

    def __init__(
        self,
        model_path: str,
        strategy: str = "cuda fp16",
        vocab: str = "rwkv_vocab_v20230424",
        device: str = "cuda",
    ):
        self.device = device
        self.model = RWKV(model=model_path, strategy=strategy)
        self.pipeline = PIPELINE(self.model, vocab)

        self.state: Optional[list] = None
        self.last_out: Optional = None
        self._lock = threading.Lock()

        # ---- 差分ストリーム制 ----
        self._committed_text: str = ""
        self._last_reaction_time: float = 0.0
        self._reaction_cooldown: float = 1.0  # リアクション間隔（秒）

        # ---- 生成制御 ----
        self.energy: float = 1.0
        self.energy_recovery: float = 0.005
        self.energy_cost_per_char: float = 0.008
        self.energy_threshold: float = 0.15

        # ---- プロアクティブ ----
        self.silence_seconds: float = 0.0
        self.proactive_threshold: float = 15.0
        self.proactive_cooldown: float = 45.0
        self.last_proactive_time: float = -999.0
        self.proactive_enabled: bool = True

        # ---- キュー ----
        self.output_queue: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # ---- 統計 ----
        self.total_tokens_generated: int = 0
        self.total_turns: int = 0

        self._reset_context()

    # ------------------------------------------------------------------
    def _reset_context(self):
        with self._lock:
            self.state = None
            self.last_out = None
            self._committed_text = ""
            self._inject_raw(self.SYSTEM_PROMPT)

    def _inject_raw(self, text: str):
        text = text.strip() + " "
        tokens = self.pipeline.encode(text)
        for t in tokens:
            self.last_out, self.state = self.model.forward([t], self.state)

    @classmethod
    def _clean_labels(cls, text: str) -> str:
        """生成結果からラベルを除去"""
        for label in cls.BAD_LABELS:
            text = text.replace(label, "").strip()
        # 空行を除去
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if not lines:
            return ""
        return lines[0]

    # ------------------------------------------------------------------
    # 公開API: 差分ストリーム制
    # ------------------------------------------------------------------
    def stream_text(self, curr_text: str) -> Optional[str]:
        """
        ユーザー入力の差分を随時stateに反映。
        削除された文字は無視（stateは巻き戻さない）。
        """
        with self._lock:
            prev = self._committed_text
            self._committed_text = curr_text

            # 差分計算（先頭からの共通部分を探す）
            common = 0
            for a, b in zip(prev, curr_text):
                if a == b:
                    common += 1
                else:
                    break
            diff = curr_text[common:]

            if not diff:
                return None

            # 差分をforward
            tokens = self.pipeline.encode(diff)
            for t in tokens:
                self.last_out, self.state = self.model.forward([t], self.state)

            # リアクション条件チェック
            if self._should_react(curr_text):
                reaction = self._generate_reaction()
                if reaction:
                    # リアクションもstateにforward
                    reaction_tokens = self.pipeline.encode(reaction + "\n")
                    for t in reaction_tokens:
                        self.last_out, self.state = self.model.forward([t], self.state)
                    self.energy -= len(reaction) * self.energy_cost_per_char
                    self._last_reaction_time = time.time()
                    self.total_turns += 1
                    return reaction
            return None

    def _should_react(self, text: str) -> bool:
        """リアクションを生成すべきか判定"""
        text_stripped = text.strip()
        if not text_stripped or len(text_stripped) < 4:
            return False
        last_char = text[-1]
        # 文末記号/区切り文字で区切られた場合、または12文字以上でリアクション
        is_punct = last_char in "。！？.!?\n 、"
        is_long = len(text_stripped) >= 12
        if not is_punct and not is_long:
            return False
        if self.energy < self.energy_threshold:
            return False
        now = time.time()
        if now - self._last_reaction_time < self._reaction_cooldown:
            return False
        return True

    def _generate_reaction(self, max_len: int = 20) -> Optional[str]:
        """短いリアクションを1文生成（ラベルなし）"""
        import torch

        temp_state = [s.clone() if isinstance(s, torch.Tensor) else s for s in self.state] if self.state else None
        temp_out = self.last_out.clone() if self.last_out is not None else None

        buf = ""
        for _ in range(max_len):
            token = self.pipeline.sample_logits(
                temp_out,
                temperature=0.7 + (1.0 - self.energy) * 0.2,
                top_p=0.3,
            )
            temp_out, temp_state = self.model.forward([token], temp_state)
            char = self.pipeline.decode([token])
            buf += char
            if any(buf.rstrip().endswith(m) for m in ("。", "！", "？", "」", "ﾞ", ".", "!", "?", "\n")):
                break

        result = self._clean_labels(buf.strip())
        if len(result) < 3:
            return None
        self.total_tokens_generated += len(result)
        return result

    # ------------------------------------------------------------------
    # プロアクティブ
    # ------------------------------------------------------------------
    def proactive_tick(self) -> Optional[str]:
        if not self.proactive_enabled:
            return None
        if self.energy < self.energy_threshold:
            return None
        if time.time() - self.last_proactive_time < self.proactive_cooldown:
            return None
        if self.silence_seconds < self.proactive_threshold:
            return None

        triggers = [
            "",
            "(何か話したくなった)\n\n",
            "(お兄ちゃんのことを考えてた)\n\n",
        ]
        trigger = triggers[self.total_turns % len(triggers)]
        with self._lock:
            if trigger:
                self._inject_raw(trigger)
            reaction = self._generate_reaction(max_len=30)
            if reaction:
                reaction_tokens = self.pipeline.encode(reaction + "\n")
                for t in reaction_tokens:
                    self.last_out, self.state = self.model.forward([t], self.state)
                self.energy -= len(reaction) * self.energy_cost_per_char
                self.last_proactive_time = time.time()
                self.silence_seconds = 0.0
                return reaction
        return None

    def tick(self, dt: float = 0.05) -> Optional[str]:
        self.energy = min(1.0, self.energy + self.energy_recovery)
        self.silence_seconds += dt
        return self.proactive_tick()

    # ------------------------------------------------------------------
    # スレッド制御
    # ------------------------------------------------------------------
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def _loop(self):
        while not self._stop_event.is_set():
            result = self.tick(dt=0.05)
            if result:
                self.output_queue.put(result)
            time.sleep(0.05)

    # ------------------------------------------------------------------
    # ユーティリティ
    # ------------------------------------------------------------------
    def get_stats(self) -> dict:
        return {
            "energy": round(self.energy, 3),
            "silence_sec": round(self.silence_seconds, 1),
            "total_turns": self.total_turns,
            "total_tokens": self.total_tokens_generated,
        }


# ----------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--strategy", default="cuda fp16")
    args = parser.parse_args()

    engine = StreamingRWKV(args.model, strategy=args.strategy)
    print("[INIT] Ready. Type text (simulating real-time input).")
    committed = ""
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() == "quit":
            break
        if text.lower() == "reset":
            engine._reset_context()
            committed = ""
            print("[System] Context reset.")
            continue

        for i in range(1, len(text) + 1):
            partial = text[:i]
            reaction = engine.stream_text(partial)
            if reaction:
                print(f"  [AI] {reaction}")
        committed = text
        print()
