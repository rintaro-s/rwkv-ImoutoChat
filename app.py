#!/usr/bin/env python3
"""
ImoutoChat - 常時ストリーミング妹チャットアプリ
RWKV-7 + faster-whisper + VOICEVOX / edge-tts
Transparent UI + VRM Background (meta-invasive layout)
"""
import os
import sys
import time
import json
import threading
import queue
from typing import Optional
import http.server
import socketserver

import gradio as gr
import numpy as np

from modules.llm_engine import StreamingRWKV
from modules.stt_engine import STTEngine
from modules.tts_engine import TTSEngine

# ------------------------------------------------------------------
# VRM 背景（直接埋め込み）
# ------------------------------------------------------------------
VRM_HTML = '''
<div style="position:fixed; top:0; left:0; width:100%; height:100%; z-index:0; pointer-events:none; background: transparent;">
    <canvas id="vrm-canvas" style="display:block; width:100%; height:100%;"></canvas>
</div>
'''

# ------------------------------------------------------------------
# カスタムCSS（完全透過・メタ侵食演出）
# ------------------------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;700&display=swap');

:root {
    --ui-fg: #f0f0f0;
    --ui-accent: #ff6b8a;
}

body {
    font-family: 'Noto Sans JP', sans-serif !important;
    background: transparent !important;
    color: var(--ui-fg) !important;
    overflow: hidden;
    text-shadow: 0 1px 4px rgba(0,0,0,0.9) !important;
}

.gradio-container {
    background: transparent !important;
    position: relative;
    z-index: 10;
}

/* ---- チャットエリア：まるでアバターに持たれているような傾き ---- */
.chatbot {
    background: rgba(0, 0, 0, 0.07) !important;
    backdrop-filter: blur(14px) saturate(130%) !important;
    -webkit-backdrop-filter: blur(14px) saturate(130%) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 20px !important;
    box-shadow: none !important;
    transform: perspective(1200px) rotateX(0.4deg);
    transform-origin: center bottom;
    animation: meta-float 6s ease-in-out infinite;
}

@keyframes meta-float {
    0%, 100% { transform: perspective(1200px) rotateX(0.4deg) translateY(0); }
    50%      { transform: perspective(1200px) rotateX(0.4deg) translateY(-3px); }
}

.message.user {
    background: rgba(0, 0, 0, 0.15) !important;
    border-radius: 18px 18px 4px 18px !important;
    color: var(--ui-fg) !important;
    border: none !important;
    text-shadow: 0 1px 3px rgba(0,0,0,0.9) !important;
}

.message.bot {
    background: rgba(0, 0, 0, 0.12) !important;
    border-radius: 18px 18px 18px 4px !important;
    color: var(--ui-fg) !important;
    border: none !important;
    text-shadow: 0 1px 3px rgba(0,0,0,0.9) !important;
}

/* ---- 入力欄：下縁で手が見えるよう極力透過 ---- */
.input-box {
    background: rgba(0, 0, 0, 0.06) !important;
    backdrop-filter: blur(12px) saturate(130%) !important;
    -webkit-backdrop-filter: blur(12px) saturate(130%) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    color: var(--ui-fg) !important;
    border-radius: 14px !important;
    box-shadow: none !important;
    text-shadow: 0 1px 3px rgba(0,0,0,0.9) !important;
}

.input-row-wrap {
    background: linear-gradient(to top, rgba(0,0,0,0.25) 0%, rgba(0,0,0,0.05) 60%, transparent 100%) !important;
    border-radius: 16px !important;
    padding: 6px !important;
    backdrop-filter: blur(12px) saturate(120%) !important;
    -webkit-backdrop-filter: blur(12px) saturate(120%) !important;
}

.energy-gauge {
    background: linear-gradient(90deg, #ff6b6b, #feca57, #48dbfb);
    height: 4px;
    border-radius: 2px;
}

.title-text {
    font-size: 2rem;
    font-weight: 700;
    color: var(--ui-accent);
    text-shadow: 0 0 20px rgba(255, 107, 138, 0.5), 0 2px 6px rgba(0,0,0,0.9);
    letter-spacing: -0.02em;
}

.status-panel {
    background: rgba(0, 0, 0, 0.07) !important;
    backdrop-filter: blur(12px) saturate(125%) !important;
    border-radius: 16px !important;
    padding: 0.8rem;
    border: 1px solid rgba(255,255,255,0.06) !important;
}

.send-btn {
    background: linear-gradient(135deg, #e94560, #ff6b8a) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.4) !important;
}

.slider-container {
    background: transparent !important;
    backdrop-filter: none !important;
    border-radius: 10px !important;
}

/* 全テキストに影を落とし、VRM背景との可読性を確保 */
p, span, label, div, h1, h2, h3, h4 {
    text-shadow: 0 1px 3px rgba(0,0,0,0.85) !important;
}
"""

# ------------------------------------------------------------------
# 感情分析（emo-test.py 準拠 + フォールバック）
# ------------------------------------------------------------------
class EmotionAnalyzer:
    def __init__(self):
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._tokenizer is not None:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self._tokenizer = AutoTokenizer.from_pretrained("neuralnaut/deberta-wrime-sentiment")
            self._model = AutoModelForSequenceClassification.from_pretrained("neuralnaut/deberta-wrime-sentiment")
        except Exception as e:
            print(f"[Emotion] DeBERTa load failed: {e}, using fallback")

    def analyze(self, text: str) -> dict:
        if not text:
            return {"emotion": "neutral", "intensity": 0.3}
        with self._lock:
            try:
                self._load()
                if self._model is None:
                    raise RuntimeError("model not loaded")
                import torch
                inputs = self._tokenizer(text, return_tensors="pt", truncation=True)
                with torch.no_grad():
                    outputs = self._model(**inputs)
                score = outputs.logits[0][0].item() * 2.0
                score = float(np.clip(score, -2.0, 2.0))

                if score <= -1.5:
                    return {"emotion": "angry", "intensity": min(1.0, abs(score) / 2.0)}
                elif score < -0.5:
                    return {"emotion": "sad", "intensity": min(1.0, abs(score) / 2.0)}
                elif score <= 0.5:
                    return {"emotion": "neutral", "intensity": 0.3}
                elif score < 1.5:
                    return {"emotion": "happy", "intensity": min(1.0, score / 2.0)}
                else:
                    return {"emotion": "happy", "intensity": 1.0}
            except Exception:
                return self._fallback(text)

    def _fallback(self, text: str) -> dict:
        t = text.lower()
        happy = ["嬉", "楽", "やった", "すご", "好き", "かわい", "最高", "happy", "喜", "わーい", "イェイ"]
        sad   = ["悲", "辛", "嫌", "ごめん", "泣", "sad", "苦", "寂", "心配", "つら", "へこ"]
        angry = ["怒", "むか", "うざ", "バカ", "angry", "馬鹿", "許さ", "ふざけ", "ムカ"]
        surprised = ["え！", "マジ", "ホント", "驚", "wow", "すげ", "えっ", "うそ", "へぇ"]

        scores = {
            "happy": sum(1 for k in happy if k in t),
            "sad": sum(1 for k in sad if k in t),
            "angry": sum(1 for k in angry if k in t),
            "surprised": sum(1 for k in surprised if k in t),
        }
        best = max(scores, key=scores.get)
        if scores[best] > 0:
            return {"emotion": best, "intensity": min(0.9, 0.35 + scores[best] * 0.2)}
        return {"emotion": "neutral", "intensity": 0.3}


# ------------------------------------------------------------------
# アプリケーション状態
# ------------------------------------------------------------------
class AppState:
    def __init__(self):
        self.llm: Optional[StreamingRWKV] = None
        self.stt: Optional[STTEngine] = None
        self.tts: Optional[TTSEngine] = None
        self.chat_history: list[dict] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._output_queue: queue.Queue[str] = queue.Queue()
        self._last_audio_text: str = ""
        self.emotion = EmotionAnalyzer()

    def init_llm(self, model_path: str, strategy: str = "cuda fp16"):
        if self.llm is not None:
            self.llm.stop()
        self.llm = StreamingRWKV(model_path, strategy=strategy)
        self.llm.start()

    def init_stt(self, model_size: str = "large-v3-turbo", device: str = "cuda"):
        self.stt = STTEngine(model_size=model_size, device=device)

    def init_tts(self, backend: str = "voicevox"):
        self.tts = TTSEngine(backend=backend)

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        if self.llm:
            self.llm.stop()

    def _loop(self):
        while self._running:
            if self.llm is None:
                time.sleep(0.5)
                continue
            try:
                msg = self.llm.output_queue.get(timeout=0.2)
                self._output_queue.put(msg)
            except queue.Empty:
                pass

    def poll_output(self) -> Optional[str]:
        try:
            return self._output_queue.get_nowait()
        except queue.Empty:
            return None

    def get_stats(self) -> dict:
        if self.llm is None:
            return {"energy": 0.0, "status": "LLM未ロード"}
        s = self.llm.get_stats()
        return {
            "energy": s["energy"],
            "silence": s["silence_sec"],
            "turns": s["total_turns"],
            "tokens": s["total_tokens"],
            "status": "待機中",
        }

    def tts_speak(self, text: str) -> Optional[tuple[int, np.ndarray]]:
        if self.tts is None or not text:
            return None
        return self.tts.speak_for_gradio(text)

    def analyze_text(self, text: str) -> str:
        """Return JSON string for VRM emotion state."""
        emo = self.emotion.analyze(text)
        payload = {
            **emo,
            "speaking": True,
            "ts": time.time(),
        }
        return json.dumps(payload, ensure_ascii=False)


STATE = AppState()

# ------------------------------------------------------------------
# Gradio UI
# ------------------------------------------------------------------
def create_ui() -> gr.Blocks:
    with gr.Blocks(title="ImoutoChat") as demo:
        # VRM背景
        gr.HTML(VRM_HTML)

        # 隠しテキストボックス：Python→JS 感情・口パク指令
        vrm_state = gr.Textbox(elem_id="vrm_state", visible=False)

        # UI（z-indexで前面）
        with gr.Column(elem_classes=["gradio-container"]):
            gr.HTML("<div class='title-text' style='text-align:center; margin:0.6rem 0;'>ImoutoChat ♡ 常時ストリーミング</div>")

            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="会話",
                        elem_classes=["chatbot"],
                        height=400,
                    )
                    audio_output = gr.Audio(
                        label="音声出力",
                        autoplay=True,
                        visible=False,
                    )

                    with gr.Row(elem_classes=["input-row-wrap"]):
                        audio_input = gr.Audio(
                            label="🎤",
                            sources=["microphone"],
                            type="numpy",
                            scale=1,
                        )
                        text_input = gr.Textbox(
                            label="",
                            placeholder="お兄ちゃん、何してるの？",
                            elem_classes=["input-box"],
                            scale=5,
                            show_label=False,
                        )

                    with gr.Row():
                        voice_toggle = gr.Checkbox(
                            label="音声出力 (TTS)", value=True
                        )
                        tts_backend = gr.Dropdown(
                            label="TTSエンジン",
                            choices=["edge", "voicevox"],
                            value="voicevox",
                        )
                        stt_toggle = gr.Checkbox(
                            label="音声認識 (STT)", value=False
                        )

                with gr.Column(scale=1):
                    gr.Markdown("### 状態")
                    energy_bar = gr.Slider(
                        label="エナジー",
                        minimum=0,
                        maximum=1,
                        value=1.0,
                        interactive=False,
                    )
                    status_text = gr.Textbox(
                        label="ステータス",
                        value="待機中",
                        interactive=False,
                    )
                    stats_text = gr.Textbox(
                        label="統計",
                        value="",
                        interactive=False,
                        lines=3,
                    )

                    gr.Markdown("### 設定")
                    import glob as _glob
                    pth_files = sorted(_glob.glob("out/lora_mirai/rwkv-*.pth"), key=lambda x: int(x.split("rwkv-")[1].split(".")[0]) if "rwkv-" in x else 0)
                    default_model = (pth_files[-1].replace(".pth", "") if pth_files else
                        "/home/s-rin/.cache/huggingface/hub/models--BlinkDL--rwkv7-g1/snapshots/1e5047e35dafe6ea761c9da05827161478e7c9d6/rwkv7-g1f-2.9b-20260420-ctx8192")
                    model_path = gr.Textbox(
                        label="モデルパス",
                        value=default_model,
                    )
                    strategy_dd = gr.Dropdown(
                        label="推論戦略",
                        choices=["cuda fp16", "cuda fp16i8", "cpu fp32"],
                        value="cuda fp16",
                    )
                    load_btn = gr.Button("モデル読み込み", elem_classes=["send-btn"])
                    reset_btn = gr.Button("会話リセット")

            # ---- タイマー ----
            poll_timer = gr.Timer(value=0.5, active=True)
            stats_timer = gr.Timer(value=1.0, active=True)

            # ------------------------------------------------------------------
            # イベント
            # ------------------------------------------------------------------
            def on_load_model(path, strategy, tts_back):
                try:
                    STATE.init_llm(path, strategy)
                    STATE.init_stt()
                    STATE.init_tts(backend=tts_back)
                    STATE.start()
                    return "モデル読み込み完了 ✅"
                except Exception as e:
                    return f"エラー: {e}"

            def on_reset():
                if STATE.llm:
                    STATE.llm._reset_context()
                STATE.chat_history = []
                return []

            def on_text_change(text, history, use_voice):
                """テキスト入力のchangeイベント。差分を随時送信。"""
                history = history or []

                if history and history[-1].get("role") == "user":
                    history[-1]["content"] = text
                else:
                    history.append({"role": "user", "content": text})

                audio_data = None
                vrm_json = json.dumps({"emotion": "neutral", "intensity": 0.3, "speaking": False, "ts": time.time()})

                if STATE.llm:
                    reaction = STATE.llm.stream_text(text)
                    if reaction:
                        history.append({"role": "assistant", "content": reaction})
                        vrm_json = STATE.analyze_text(reaction)
                        if use_voice and STATE.tts:
                            audio_data = STATE.tts_speak(reaction)

                if audio_data:
                    return history, gr.Audio(value=audio_data, visible=True), vrm_json
                return history, gr.skip(), vrm_json

            def on_audio_change(audio, history, use_voice, stt_on):
                """音声入力のchangeイベント。STTしてstream_textに流す。"""
                if not stt_on or audio is None or STATE.stt is None:
                    return gr.skip(), gr.skip(), json.dumps({"emotion": "neutral", "intensity": 0.3, "speaking": False, "ts": time.time()})

                text = STATE.stt.transcribe_gradio_audio(audio)
                if not text or text == STATE._last_audio_text:
                    return gr.skip(), gr.skip(), json.dumps({"emotion": "neutral", "intensity": 0.3, "speaking": False, "ts": time.time()})
                STATE._last_audio_text = text

                if history and history[-1].get("role") == "user":
                    history[-1]["content"] = text
                else:
                    history.append({"role": "user", "content": text})

                audio_data = None
                vrm_json = json.dumps({"emotion": "neutral", "intensity": 0.3, "speaking": False, "ts": time.time()})
                if STATE.llm:
                    reaction = STATE.llm.stream_text(text)
                    if reaction:
                        history.append({"role": "assistant", "content": reaction})
                        vrm_json = STATE.analyze_text(reaction)
                        if use_voice and STATE.tts:
                            audio_data = STATE.tts_speak(reaction)

                if audio_data:
                    return history, gr.Audio(value=audio_data, visible=True), vrm_json
                return history, gr.skip(), vrm_json

            def on_poll(history, use_voice):
                history = history or []
                updated = False
                audio_data = None
                last_text = ""

                while True:
                    msg = STATE.poll_output()
                    if msg is None:
                        break
                    history.append({"role": "assistant", "content": msg})
                    updated = True
                    last_text = msg
                    if use_voice:
                        audio_data = STATE.tts_speak(msg)

                vrm_json = STATE.analyze_text(last_text) if (updated and last_text) else json.dumps({"emotion": "neutral", "intensity": 0.3, "speaking": False, "ts": time.time()})

                if updated:
                    if audio_data:
                        return history, gr.Audio(value=audio_data, visible=True), vrm_json
                    else:
                        return history, gr.skip(), vrm_json
                return gr.skip()

            def refresh_stats():
                s = STATE.get_stats()
                energy = s.get("energy", 0.0)
                status = s.get("status", "待機中")
                stats = (
                    f"ターン数: {s.get('turns', 0)}\n"
                    f"生成トークン: {s.get('tokens', 0)}\n"
                    f"無入力: {s.get('silence', 0):.1f}s"
                )
                return energy, status, stats

            load_btn.click(on_load_model, [model_path, strategy_dd, tts_backend], status_text)
            reset_btn.click(on_reset, None, chatbot)

            text_input.change(
                on_text_change,
                [text_input, chatbot, voice_toggle],
                [chatbot, audio_output, vrm_state],
            )

            audio_input.change(
                on_audio_change,
                [audio_input, chatbot, voice_toggle, stt_toggle],
                [chatbot, audio_output, vrm_state],
            )

            poll_timer.tick(
                on_poll,
                [chatbot, voice_toggle],
                [chatbot, audio_output, vrm_state],
            )
            stats_timer.tick(
                refresh_stats,
                None,
                [energy_bar, status_text, stats_text],
            )

    return demo


# ------------------------------------------------------------------
# Start HTTP server for VRM file serving
# ------------------------------------------------------------------
def start_vrm_server(port=8080):
    """起動スレッドでHTTPサーバーを実行（VRMファイル提供用、CORS対応）"""

    class CORSRequestHandler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(200)
            self.end_headers()

    os.chdir(os.path.dirname(__file__))
    with socketserver.TCPServer(("", port), CORSRequestHandler) as httpd:
        print(f"[HTTP] VRM server started on http://localhost:{port}")
        httpd.serve_forever()


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    # Start VRM HTTP server in background
    vrm_server_thread = threading.Thread(target=start_vrm_server, kwargs={"port": 8080}, daemon=True)
    vrm_server_thread.start()
    time.sleep(1)  # Wait for server to start

    demo = create_ui()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=CUSTOM_CSS,
        show_error=True,
        head="""
        <script type="importmap">
        {
          "imports": {
            "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
            "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/",
            "@pixiv/three-vrm": "https://unpkg.com/@pixiv/three-vrm@3.0.0/lib/three-vrm.module.js"
          }
        }
        </script>
        <script type="module">
        (async () => {
          try {
            const THREE = await import('three');
            const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
            const { VRMLoaderPlugin, VRMUtils } = await import('@pixiv/three-vrm');

            // Wait for canvas
            let canvas = document.getElementById('vrm-canvas');
            let maxWait = 50;
            while (!canvas && maxWait-- > 0) {
              await new Promise(r => setTimeout(r, 100));
              canvas = document.getElementById('vrm-canvas');
            }
            if (!canvas) { console.error('[VRM] Canvas not found'); return; }

            // Renderer
            const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
            renderer.toneMapping = THREE.ACESFilmicToneMapping;
            renderer.toneMappingExposure = 1.1;

            // Scene & Camera
            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(28, window.innerWidth / window.innerHeight, 0.1, 100);
            // 初期値（最終的にはVRMロード後にAABBで自動フィット）
            camera.position.set(0, 1.2, 3.4);
            camera.lookAt(0, 0.9, 0);

            // Lighting
            const light1 = new THREE.DirectionalLight(0xffffff, 1.6);
            light1.position.set(3, 4, 2);
            scene.add(light1);
            const light2 = new THREE.DirectionalLight(0xffeecc, 0.7);
            light2.position.set(-3, 2, -2);
            scene.add(light2);
            const ambLight = new THREE.AmbientLight(0x6677cc, 0.5);
            scene.add(ambLight);
            const rim = new THREE.DirectionalLight(0xff99aa, 0.6);
            rim.position.set(0, -1, 3);
            scene.add(rim);

            // Load VRM
            const loader = new GLTFLoader();
            loader.register(parser => new VRMLoaderPlugin(parser));

            loader.load('http://localhost:8080/Sosorp.vrm',
              (gltf) => {
                console.log('[VRM] Model loaded successfully');
                const vrm = gltf.userData.vrm;
                VRMUtils.removeUnnecessaryVertices(gltf.scene);
                VRMUtils.removeUnnecessaryJoints(gltf.scene);
                scene.add(vrm.scene);

                                // VRM0/VRM1の座標差を吸収（可能なら）
                                try { VRMUtils.rotateVRM0(vrm); } catch(e) {}

                                // AABBで足元合わせ + カメラ自動フィット（見切れ防止）
                                const fitAvatarToView = () => {
                                    try { vrm.update(0); } catch(e) {}

                                    const box = new THREE.Box3().setFromObject(vrm.scene);
                                    const center = box.getCenter(new THREE.Vector3());
                                    const size = box.getSize(new THREE.Vector3());
                                    const bottomY = box.min.y;

                                    // 足元を y=0、X/Z は中心へ寄せる
                                    vrm.scene.position.x -= center.x;
                                    vrm.scene.position.z -= center.z;
                                    vrm.scene.position.y -= bottomY;

                                    const box2 = new THREE.Box3().setFromObject(vrm.scene);
                                    const size2 = box2.getSize(new THREE.Vector3());

                                    // 高さでフィット（全身が入ることを最優先）
                                    const fov = camera.fov * (Math.PI / 180);
                                    const targetY = size2.y * 0.52;
                                    const camY = size2.y * 0.78;
                                    const fitHeight = Math.max(size2.y, 0.001);
                                    const distance = (fitHeight * 0.55) / Math.tan(fov / 2);

                                    camera.position.set(0, camY, distance * 1.15);
                                    camera.lookAt(0, targetY, 0);
                                };

                                fitAvatarToView();
                                vrm.scene.rotation.y = 0;

                // ---- 感情・口パク状態（Python連携） ----
                let targetEmotion = { emotion: 'neutral', intensity: 0.35, speaking: false, ts: 0 };
                const currentExpr = { happy:0, sad:0, angry:0, relaxed:0, surprised:0, neutral:0.5, aa:0, ih:0, ou:0, ee:0, oh:0, blink:0, blinkLeft:0, blinkRight:0 };

                const lerp = (a, b, t) => a + (b - a) * t;

                                // vrm_state購読（GradioのDOM差異に強くする）
                                const parseAndApplyState = (raw) => {
                                    if (!raw) return;
                                    try {
                                        const p = JSON.parse(raw);
                                        if (p && p.ts && (!targetEmotion.ts || p.ts >= targetEmotion.ts)) {
                                            targetEmotion = { ...targetEmotion, ...p };
                                        }
                                    } catch(e) {}
                                };

                                const getVrmStateEl = () => {
                                    const root = document.getElementById('vrm_state');
                                    if (!root) return null;
                                    return root.querySelector('textarea') || root.querySelector('input') || null;
                                };

                                let stateEl = null;
                                const stateAttachTimer = setInterval(() => {
                                    const el = getVrmStateEl();
                                    if (!el || el === stateEl) return;
                                    stateEl = el;
                                    parseAndApplyState(el.value);
                                    el.addEventListener('input', () => parseAndApplyState(el.value));
                                    el.addEventListener('change', () => parseAndApplyState(el.value));
                                    clearInterval(stateAttachTimer);
                                }, 100);

                                // フォールバック（プログラム更新でイベントが飛ばないケース向け）
                                let lastStateRaw = '';
                                setInterval(() => {
                                    const el = stateEl || getVrmStateEl();
                                    if (!el) return;
                                    if (el.value && el.value !== lastStateRaw) {
                                        lastStateRaw = el.value;
                                        parseAndApplyState(lastStateRaw);
                                    }
                                }, 120);

                const clock = new THREE.Clock();
                let prevTime = 0;

                                // Boneノード取得（VRM0/VRM1でAPI差異があるのでフォールバック）
                                const getBone = (name) => {
                                    try {
                                        const h = vrm && vrm.humanoid;
                                        if (!h) return null;
                                        if (h.getNormalizedBoneNode) {
                                            const n = h.getNormalizedBoneNode(name);
                                            if (n) return n;
                                        }
                                        if (h.getRawBoneNode) {
                                            const n = h.getRawBoneNode(name);
                                            if (n) return n;
                                        }
                                        if (h.getBoneNode) {
                                            const n = h.getBoneNode(name);
                                            if (n) return n;
                                        }
                                    } catch(e) {}
                                    return null;
                                };

                const animate = () => {
                  requestAnimationFrame(animate);
                  const time = clock.getElapsedTime();
                  const deltaTime = Math.min(time - prevTime, 0.1);
                  prevTime = time;

                  // 発話状態の自動減衰（3秒で消える）
                  const now = Date.now() / 1000;
                  const isSpeaking = targetEmotion.speaking && (now - targetEmotion.ts < 3.0);

                  // ---- ボーン制御（ちゃんと計算） ----
                  if (vrm && vrm.humanoid) {
                    const h = vrm.humanoid;

                    // 呼吸・待機揺れ
                    const breath = Math.sin(time * 1.4) * 0.015;
                    const swayY = Math.sin(time * 0.35) * 0.04;

                    // Hips: 安定基盤、微動
                    const node_hips = getBone('hips');
                    if (node_hips) {
                                            node_hips.position.y = breath;
                      node_hips.rotation.y = swayY * 0.3;
                      node_hips.rotation.x = Math.sin(time * 0.25) * 0.01;
                    }

                    // Spine: 画面（ユーザー）に少し傾ける
                    const node_spine = getBone('spine');
                    if (node_spine) {
                      node_spine.rotation.x = 0.12 + Math.sin(time * 0.4) * 0.025;
                      node_spine.rotation.z = Math.sin(time * 0.3) * 0.02;
                    }

                    // Chest: 前傾
                    const node_chest = getBone('chest');
                    if (node_chest) {
                      node_chest.rotation.x = 0.08 + Math.sin(time * 0.35) * 0.02;
                      node_chest.rotation.y = Math.sin(time * 0.28) * 0.03;
                    }

                    // Neck: ユーザー方向
                    const node_neck = getBone('neck');
                    if (node_neck) {
                      node_neck.rotation.x = -0.12 + Math.sin(time * 0.3) * 0.03;
                      node_neck.rotation.y = Math.sin(time * 0.22) * 0.07;
                    }

                    // Head: 少しうつむき気味でUIを見下ろす
                    const node_head = getBone('head');
                    if (node_head) {
                      node_head.rotation.x = -0.08 + Math.sin(time * 0.2) * 0.03;
                      node_head.rotation.y = Math.sin(time * 0.18) * 0.05;
                      node_head.rotation.z = Math.cos(time * 0.15) * 0.03;
                    }

                    // ---- 両腕：画面下縁にかけるように前に伸ばす ----
                    // 左腕
                    const node_lUA = getBone('leftUpperArm');
                    if (node_lUA) {
                      node_lUA.rotation.x = 1.15 + Math.sin(time * 0.5) * 0.04;   // 前方へ ~66deg
                      node_lUA.rotation.z = -0.35 + Math.sin(time * 0.4) * 0.03;  // 体側から外へ少し
                      node_lUA.rotation.y = 0.1 + Math.sin(time * 0.45) * 0.04;
                    }
                    const node_lLA = getBone('leftLowerArm');
                    if (node_lLA) {
                      node_lLA.rotation.x = 0.55 + Math.sin(time * 0.6 + 0.5) * 0.06; // 肘曲げ
                      node_lLA.rotation.z = 0.05 + Math.sin(time * 0.7) * 0.03;
                    }
                    const node_lHand = getBone('leftHand');
                    if (node_lHand) {
                      node_lHand.rotation.x = -0.25 + Math.sin(time * 0.8) * 0.06; // 手首を手前へ
                      node_lHand.rotation.z = 0.15 + Math.sin(time * 0.9) * 0.08;
                      node_lHand.rotation.y = 0.1 + Math.sin(time * 0.75) * 0.05;
                    }

                    // 右腕（ミラー+位相ずらし）
                    const node_rUA = getBone('rightUpperArm');
                    if (node_rUA) {
                      node_rUA.rotation.x = 1.15 + Math.sin(time * 0.5 + 1.2) * 0.04;
                      node_rUA.rotation.z = 0.35 - Math.sin(time * 0.4 + 1.2) * 0.03;
                      node_rUA.rotation.y = -0.1 - Math.sin(time * 0.45 + 1.2) * 0.04;
                    }
                    const node_rLA = getBone('rightLowerArm');
                    if (node_rLA) {
                      node_rLA.rotation.x = 0.55 + Math.sin(time * 0.6 + 1.7) * 0.06;
                      node_rLA.rotation.z = -0.05 - Math.sin(time * 0.7 + 1.2) * 0.03;
                    }
                    const node_rHand = getBone('rightHand');
                    if (node_rHand) {
                      node_rHand.rotation.x = -0.25 + Math.sin(time * 0.8 + 1.2) * 0.06;
                      node_rHand.rotation.z = -0.15 - Math.sin(time * 0.9 + 1.2) * 0.08;
                      node_rHand.rotation.y = -0.1 - Math.sin(time * 0.75 + 1.2) * 0.05;
                    }

                    // 脚：安定
                    const node_lUL = getBone('leftUpperLeg');
                    if (node_lUL) { node_lUL.rotation.x = Math.sin(time * 0.3) * 0.03; }
                    const node_rUL = getBone('rightUpperLeg');
                    if (node_rUL) { node_rUL.rotation.x = -Math.sin(time * 0.3) * 0.03; }
                  }

                  // ---- 表情制御（感情連動 + 口パク） ----
                  if (vrm && vrm.expressionManager) {
                    const em = targetEmotion.emotion || 'neutral';
                    const intens = targetEmotion.intensity || 0.3;
                    const exprLerp = 1.0 - Math.exp(-deltaTime * 4.5); // ~220ms で追従

                    // ターゲット値構築
                    let targets = { happy:0, sad:0, angry:0, relaxed:0, surprised:0, neutral:0.2 };
                    switch(em) {
                      case 'happy':
                      case 'positive':
                        targets.happy = intens;
                        targets.relaxed = intens * 0.4;
                        break;
                      case 'sad':
                      case 'negative':
                        targets.sad = intens;
                        targets.relaxed = intens * 0.2;
                        break;
                      case 'angry':
                        targets.angry = intens;
                        break;
                      case 'surprised':
                        targets.surprised = intens;
                        targets.happy = intens * 0.2;
                        break;
                      default:
                        targets.neutral = 0.4;
                        targets.relaxed = 0.3;
                        break;
                    }

                                        // 表情の微変化（一定すぎるのを回避）
                                        const micro = (Math.sin(time * 0.55) * 0.5 + 0.5);
                                        targets.relaxed = Math.min(1, targets.relaxed + micro * 0.08);
                                        targets.happy = Math.min(1, targets.happy + (Math.sin(time * 0.22) * 0.5 + 0.5) * 0.05);

                    // 口パク（発話中）
                    if (isSpeaking) {
                      const spk = time * 14;
                      targets.aa = (Math.sin(spk) * 0.5 + 0.5) * 0.55;          // あ
                      targets.ih = (Math.sin(spk * 1.4 + 1.3) * 0.5 + 0.5) * 0.35; // い
                      targets.ou = (Math.sin(spk * 0.9 + 2.7) * 0.5 + 0.5) * 0.25; // う
                                            targets.ee = targets.ih * 0.7;
                                            targets.oh = targets.ou * 0.8;
                    } else {
                      targets.aa = 0;
                      targets.ih = 0;
                      targets.ou = 0;
                                            targets.ee = 0;
                                            targets.oh = 0;
                    }

                    // スムーズ補間 & 適用
                    for (const [key, val] of Object.entries(targets)) {
                      const cur = currentExpr[key] || 0;
                      const nxt = lerp(cur, val, exprLerp);
                      currentExpr[key] = nxt;
                      try { vrm.expressionManager.setValue(key, nxt); } catch(e) {}
                    }

                    // まばたき（自然周期）
                    const blinkCycle = (time * 0.65) % 3.8;
                    const blink = (blinkCycle > 3.55 || blinkCycle < 0.08) ? 1 : 0;
                                        currentExpr.blink = blink;
                    currentExpr.blinkLeft = blink;
                    currentExpr.blinkRight = blink;
                    try {
                      vrm.expressionManager.setValue('blinkLeft', blink);
                      vrm.expressionManager.setValue('blinkRight', blink);
                    } catch(e) {}
                                        try { vrm.expressionManager.setValue('blink', blink); } catch(e) {}
                  }

                  if (vrm) { vrm.update(deltaTime); }
                  renderer.render(scene, camera);
                };

                                // Canvas: UIの背面に固定（UIをガラス化して“侵食”を見せる）
                                const canvasElem = document.getElementById('vrm-canvas');
                                if (canvasElem) {
                                    canvasElem.style.position = 'fixed';
                                    canvasElem.style.top = '0';
                                    canvasElem.style.left = '0';
                                    canvasElem.style.width = '100%';
                                    canvasElem.style.height = '100%';
                                    canvasElem.style.zIndex = 0;
                                    canvasElem.style.pointerEvents = 'none';
                                }

                                // UI hold behaviour: 両手が下端/入力欄に寄ったらUIを“持ち上げる・傾ける”
                                const uiElem = document.querySelector('.gradio-container');
                                let currentUiOffset = 0;
                                let currentUiTilt = 0;
                                const worldToScreen = (pos) => {
                                    const vec = pos.clone().project(camera);
                                    return {
                                        x: (vec.x + 1) / 2 * window.innerWidth,
                                        y: (-vec.y + 1) / 2 * window.innerHeight
                                    };
                                };

                                (function updateUI(){
                                    requestAnimationFrame(updateUI);
                                    try {
                                        if (!uiElem) return;

                                        const lh = getBone('leftHand') || getBone('leftLowerArm') || getBone('leftUpperArm');
                                        const rh = getBone('rightHand') || getBone('rightLowerArm') || getBone('rightUpperArm');

                                        if (!lh && !rh) {
                                            currentUiOffset = lerp(currentUiOffset, 0, 0.08);
                                            currentUiTilt = lerp(currentUiTilt, 0, 0.08);
                                            uiElem.style.transformOrigin = 'center bottom';
                                            uiElem.style.transform = `translate3d(0, ${-Math.abs(currentUiOffset)}px, 0) rotateZ(${currentUiTilt}deg)`;
                                            uiElem.style.willChange = 'transform';
                                            return;
                                        }

                                        const rect = uiElem.getBoundingClientRect();
                                        const computeHandInfluence = (handNode, side) => {
                                            if (!handNode) return { lift: 0, tilt: 0 };
                                            const wp = new THREE.Vector3();
                                            handNode.getWorldPosition(wp);
                                            const sc = worldToScreen(wp);
                                            const bottomGap = window.innerHeight - sc.y;
                                            const nearBottom = Math.max(0, 90 - bottomGap) / 90; // 0..1
                                            const nearUI = (sc.x >= rect.left - 40 && sc.x <= rect.right + 40 && sc.y >= rect.top - 120 && sc.y <= rect.bottom + 120) ? 1 : 0;
                                            const strength = nearBottom * (0.35 + 0.65 * nearUI);
                                            const lift = 28 * strength;
                                            const tilt = (side === 'L' ? -1 : 1) * 2.4 * strength;
                                            return { lift, tilt };
                                        };

                                        const li = computeHandInfluence(lh, 'L');
                                        const ri = computeHandInfluence(rh, 'R');
                                        const desiredOffset = Math.max(li.lift, ri.lift);
                                        const desiredTilt = li.tilt + ri.tilt;

                                        currentUiOffset = lerp(currentUiOffset, desiredOffset, 0.07);
                                        currentUiTilt = lerp(currentUiTilt, desiredTilt, 0.07);
                                        uiElem.style.transformOrigin = 'center bottom';
                                        uiElem.style.transform = `translate3d(0, ${-Math.abs(currentUiOffset)}px, 0) rotateZ(${currentUiTilt}deg)`;
                                        uiElem.style.willChange = 'transform';
                                    } catch(e) {
                                        // ignore
                                    }
                                })();

                                animate();
              },
              undefined,
              (error) => { console.error('[VRM] Failed to load model:', error); }
            );

            window.addEventListener('resize', () => {
              const w = window.innerWidth;
              const h = window.innerHeight;
              camera.aspect = w / h;
              camera.updateProjectionMatrix();
              renderer.setSize(w, h);
            });

            console.log('[VRM] Initialization complete');
          } catch (error) {
            console.error('[VRM] Initialization error:', error);
          }
        })();
        </script>
        """
    )
