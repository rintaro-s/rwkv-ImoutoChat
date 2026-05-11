#!/usr/bin/env python3
"""
TTS Engine
- edge-tts (online, high quality, easy)
- sherpa-onnx (offline, extensible with ONNX models)
"""
import os
import io
import asyncio
import tempfile
import subprocess
from typing import Optional, Literal
from pathlib import Path

import numpy as np
import soundfile as sf

BACKEND = Literal["edge", "sherpa", "voicevox"]


class TTSEngine:
    """
    テキスト読み上げエンジン。
    edge-tts をデフォルトとし、sherpa-onnx が利用可能ならオフラインにも対応。
    """

    def __init__(
        self,
        backend: BACKEND = "edge",
        edge_voice: str = "ja-JP-NanamiNeural",
        edge_rate: str = "+0%",
        edge_pitch: str = "+0Hz",
        sherpa_model_dir: Optional[str] = None,
        voicevox_url: str = "http://localhost:50021",
        voicevox_speaker_id: int = 1,
    ):
        self.backend = backend
        self.edge_voice = edge_voice
        self.edge_rate = edge_rate
        self.edge_pitch = edge_pitch
        self.sherpa_model_dir = sherpa_model_dir
        self.voicevox_url = voicevox_url.rstrip("/")
        self.voicevox_speaker_id = voicevox_speaker_id

        if backend == "sherpa":
            self._init_sherpa()
        elif backend == "voicevox":
            self._init_voicevox()
        else:
            self._init_edge()

    # ------------------------------------------------------------------
    # edge-tts
    # ------------------------------------------------------------------
    def _init_edge(self):
        try:
            import edge_tts
            self.edge_tts = edge_tts
        except ImportError:
            raise RuntimeError("edge-tts is not installed. Run: pip install edge-tts")
        print(f"[TTS] edge-tts ready (voice={self.edge_voice})")

    async def _edge_speak_async(self, text: str, output_path: str):
        communicate = self.edge_tts.Communicate(
            text, self.edge_voice, rate=self.edge_rate, pitch=self.edge_pitch
        )
        await communicate.save(output_path)

    def _edge_speak(self, text: str, output_path: str):
        asyncio.run(self._edge_speak_async(text, output_path))

    # ------------------------------------------------------------------
    # VOICEVOX
    # ------------------------------------------------------------------
    def _init_voicevox(self):
        try:
            import requests
            self.requests = requests
            res = self.requests.get(f"{self.voicevox_url}/version", timeout=5)
            res.raise_for_status()
            print(f"[TTS] VOICEVOX ready (url={self.voicevox_url}, speaker={self.voicevox_speaker_id})")
        except Exception as e:
            print(f"[TTS] VOICEVOX not available ({e}), falling back to edge-tts")
            self.backend = "edge"
            self._init_edge()

    def _voicevox_speak(self, text: str, output_path: str):
        query_res = self.requests.post(
            f"{self.voicevox_url}/audio_query",
            params={"text": text, "speaker": self.voicevox_speaker_id},
            timeout=10,
        )
        query_res.raise_for_status()
        query = query_res.json()

        wav_res = self.requests.post(
            f"{self.voicevox_url}/synthesis",
            params={"speaker": self.voicevox_speaker_id},
            json=query,
            timeout=30,
        )
        wav_res.raise_for_status()

        with open(output_path, "wb") as f:
            f.write(wav_res.content)

    # ------------------------------------------------------------------
    # sherpa-onnx (offline)
    # ------------------------------------------------------------------
    def _init_sherpa(self):
        try:
            from sherpa_onnx import OfflineTts, OfflineTtsConfig
            self.OfflineTts = OfflineTts
            self.OfflineTtsConfig = OfflineTtsConfig
        except ImportError:
            raise RuntimeError("sherpa-onnx is not installed. Run: pip install sherpa-onnx")

        if self.sherpa_model_dir is None or not Path(self.sherpa_model_dir).exists():
            raise RuntimeError(
                f"sherpa-onnx model directory not found: {self.sherpa_model_dir}\n"
                "Download a model first, e.g.:\n"
                "  https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models"
            )

        model_dir = Path(self.sherpa_model_dir)
        # auto-detect files
        onnx_files = list(model_dir.glob("*.onnx"))
        if not onnx_files:
            raise RuntimeError(f"No .onnx found in {model_dir}")
        model = onnx_files[0]
        tokens = model_dir / "tokens.txt"
        lexicon = model_dir / "lexicon.txt" if (model_dir / "lexicon.txt").exists() else ""
        dict_dir = model_dir / "dict" if (model_dir / "dict").is_dir() else ""

        config = self.OfflineTtsConfig(
            model=self.OfflineTtsModelConfig(
                vits=self.OfflineTtsVitsModelConfig(
                    model=str(model),
                    lexicon=str(lexicon) if lexicon else "",
                    tokens=str(tokens),
                    data_dir=str(dict_dir) if dict_dir else "",
                ),
                num_threads=2,
                debug=False,
                provider="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "-1" else "cpu",
            ),
            rule_fsts="",
            rule_fars="",
            max_num_sentences=1,
        )
        self.tts = self.OfflineTts(config)
        print(f"[TTS] sherpa-onnx ready (model={model.name})")

    def _sherpa_speak(self, text: str, output_path: str, sid: int = 0, speed: float = 1.0):
        audio = self.tts.generate(text, sid=sid, speed=speed)
        samples = np.array(audio.samples, dtype=np.float32) * 32767
        samples = samples.astype(np.int16)
        sf.write(output_path, samples, audio.sample_rate, subtype="PCM_16")

    # ------------------------------------------------------------------
    # 共通API
    # ------------------------------------------------------------------
    def speak(self, text: str, output_path: Optional[str] = None) -> str:
        """
        textを音声合成してファイルに保存。保存先パスを返す。
        output_path が None なら一時ファイルを作成。
        """
        if not text or not text.strip():
            return ""
        if output_path is None:
            fd, output_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)

        if self.backend == "edge":
            self._edge_speak(text, output_path)
        elif self.backend == "sherpa":
            self._sherpa_speak(text, output_path)
        elif self.backend == "voicevox":
            self._voicevox_speak(text, output_path)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        return output_path

    def speak_to_numpy(self, text: str) -> tuple[np.ndarray, int]:
        """
        音声合成して (samples_float32, sample_rate) を返す。
        """
        path = self.speak(text)
        data, sr = sf.read(path, dtype="float32")
        os.unlink(path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data, sr

    # ------------------------------------------------------------------
    # Gradio統合
    # ------------------------------------------------------------------
    def speak_for_gradio(self, text: str) -> tuple[int, np.ndarray]:
        """Gradio Audioコンポーネント用 (sample_rate, numpy_array)"""
        data, sr = self.speak_to_numpy(text)
        return sr, data


# ----------------------------------------------------------------------
# 簡易テスト
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="おはよう、お兄ちゃん。今日は何するの？")
    parser.add_argument("--backend", default="edge")
    parser.add_argument("--out", default="/tmp/tts_test.wav")
    args = parser.parse_args()

    engine = TTSEngine(backend=args.backend)
    path = engine.speak(args.text, args.out)
    print(f"[OK] Saved to {path}")
