#!/usr/bin/env python3
"""
STT Engine (faster-whisper)
リアルタイム音声認識対応
"""
import os
import io
import time
import wave
import tempfile
import threading
import numpy as np
from typing import Optional, Callable, Iterator

# faster-whisper
try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None


class STTEngine:
    """
    faster-whisper ベースのSTTエンジン。
    マイク入力のストリーム処理と、ファイル入力の両方に対応。
    """

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "int8_float16",
        beam_size: int = 5,
        vad_filter: bool = True,
    ):
        if WhisperModel is None:
            raise RuntimeError("faster-whisper is not installed. Run: pip install faster-whisper")

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter

        print(f"[STT] Loading WhisperModel: {model_size} ({device}, {compute_type}) ...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        print("[STT] Model loaded.")

        # リアルタイム用バッファ
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # ファイル/バッチ処理
    # ------------------------------------------------------------------
    def transcribe_file(self, audio_path: str, language: Optional[str] = "ja") -> str:
        """音声ファイルを文字起こしして全文を返す。"""
        segments, info = self.model.transcribe(
            audio_path,
            language=language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
        )
        texts = [seg.text for seg in segments]
        return "".join(texts).strip()

    def transcribe_bytes(self, audio_bytes: bytes, sample_rate: int = 16000, language: Optional[str] = "ja") -> str:
        """生のPCM bytes (int16) を文字起こし。"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name
            self._write_wav(f, audio_bytes, sample_rate)
        try:
            return self.transcribe_file(wav_path, language=language)
        finally:
            os.unlink(wav_path)

    def transcribe_numpy(self, audio_array: np.ndarray, sample_rate: int = 16000, language: Optional[str] = "ja") -> str:
        """numpy float32 array (-1.0〜1.0) を文字起こし。"""
        int16 = (audio_array * 32767).astype(np.int16)
        return self.transcribe_bytes(int16.tobytes(), sample_rate, language)

    @staticmethod
    def _write_wav(f, pcm_bytes: bytes, sample_rate: int):
        with wave.open(f, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)

    # ------------------------------------------------------------------
    # リアルタイムストリーミング（簡易版）
    # ------------------------------------------------------------------
    def start_stream(self, callback: Callable[[str], None], chunk_sec: float = 2.0):
        """
        バックグラウンドで定期的にバッファをflushして認識。
        注意: マイクからの直接読み取りは行わない。上位で取得したbytesを feed() すること。
        """
        self._running = True
        self._thread = threading.Thread(
            target=self._stream_loop, args=(callback, chunk_sec), daemon=True
        )
        self._thread.start()

    def stop_stream(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)

    def feed(self, pcm_bytes: bytes):
        """リアルタイム認識用にPCMデータをバッファに追加。"""
        with self._lock:
            self._buffer.extend(pcm_bytes)

    def _stream_loop(self, callback: Callable[[str], None], chunk_sec: float):
        """一定間隔でバッファを取り出して認識。"""
        sample_rate = 16000
        bytes_per_sec = sample_rate * 2  # 16bit mono
        while self._running:
            time.sleep(chunk_sec)
            with self._lock:
                chunk = bytes(self._buffer)
                self._buffer.clear()
            if len(chunk) < bytes_per_sec * 0.5:
                continue  # 短すぎる
            text = self.transcribe_bytes(chunk, sample_rate=sample_rate)
            if text:
                callback(text)

    # ------------------------------------------------------------------
    # Gradio統合用ヘルパー
    # ------------------------------------------------------------------
    def transcribe_gradio_audio(self, audio_tuple) -> str:
        """
        Gradioのaudioコンポーネントからの入力を処理。
        audio_tuple = (sample_rate, numpy_array)
        """
        if audio_tuple is None:
            return ""
        sr, data = audio_tuple
        # mono化
        if data.ndim > 1:
            data = data.mean(axis=1)
        # resample if needed (簡易)
        if sr != 16000:
            import scipy.signal
            num_samples = int(len(data) * 16000 / sr)
            data = scipy.signal.resample(data, num_samples)
        return self.transcribe_numpy(data, sample_rate=16000)


# ----------------------------------------------------------------------
# 簡易テスト
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audio", default=None)
    args = parser.parse_args()

    engine = STTEngine(model_size=args.model, device=args.device)
    if args.audio:
        text = engine.transcribe_file(args.audio)
        print("[RESULT]", text)
    else:
        print("[INFO] No --audio provided. STT engine is ready.")
