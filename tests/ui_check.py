"""
UI check for 森林語音助理, written after the `webapp-testing` skill
(https://github.com/anthropics/skills/tree/main/skills/webapp-testing):

  * start a local server, then a native Python Playwright script (sync API, headless Chromium)
  * wait for `networkidle` before inspecting the DOM (reconnaissance-then-action)
  * capture console logs and screenshots

Headless Chromium has no real GPU and the 1.4 GB model is too large for a test, so the script
stubs only the heavy dependencies: navigator.gpu, the Transformers.js CDN module, the ONNX
Runtime CDN script and the Silero VAD file. Everything in index.html / app.js / style.css runs for real.

Usage:
    python3 tests/ui_check.py            # screenshots go to docs/screenshots/
"""
import io
import math
import os
import socket
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "docs" / "screenshots"
PORT = 8765
BASE = f"http://localhost:{PORT}/index.html"

# ---------------------------------------------------------------- stubs
FAKE_GPU = """
Object.defineProperty(navigator, 'gpu', { value: {
  requestAdapter: async () => ({ info: { description: 'Test GPU' }, requestAdapterInfo: async () => ({ description: 'Test GPU' }) })
}});
"""

# Minimal stand-in for @huggingface/transformers exporting the 4 names app.js imports.
FAKE_TRANSFORMERS = r"""
const SCRIPTS = {
  transcribe: ['歡迎來到森林語音助理，今天我們來介紹這個網頁應用程式。',
               '所有的語音辨識都在你的瀏覽器裡完成，聲音不會上傳到伺服器。',
               '轉寫完成後可以複製文字，或下載成字幕檔。'],
  translate_en: ['Welcome to the Forest Voice Assistant. Today we will introduce this web app.',
                 'All speech recognition runs inside your browser, so your voice never leaves the device.',
                 'When it finishes you can copy the text or download it as a subtitle file.'],
};
let call = 0;
export class Tensor { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } }
export class TextStreamer { constructor(tok, opts) { this.cb = opts.callback_function; } }
export const AutoProcessor = { from_pretrained: async () => {
  const p = async (text) => ({ text });
  p.tokenizer = { apply_chat_template: (m) => m[0].content };
  return p;
}};
export const GraniteSpeechForConditionalGeneration = { from_pretrained: async (id, opts) => {
  for (let i = 1; i <= 10; i++) {
    opts.progress_callback?.({ status: 'progress', file: 'decoder.onnx', loaded: i * 140e6, total: 1400e6 });
    await new Promise(r => setTimeout(r, 30));
  }
  return {
    config: {},
    _merge_input_ids_with_audio_features() {},
    async generate({ text, streamer }) {
      const lang = /English/.test(text.text || text) ? 'translate_en' : 'transcribe';
      const sentence = SCRIPTS[lang][call++ % 3];
      const pieces = lang === 'transcribe' ? [...sentence] : sentence.split(/(?<= )/);
      for (const piece of pieces) { streamer.cb(piece); await new Promise(r => setTimeout(r, 18)); }
    },
  };
}};
"""

# ONNX Runtime stand-in for vad.js: "speech" whenever the 32 ms chunk has energy.
FAKE_ORT = r"""
window.ort = {
  Tensor: class { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } },
  InferenceSession: { create: async () => ({
    run: async ({ input }) => {
      let e = 0; for (const v of input.data) e += v * v;
      const rms = Math.sqrt(e / input.data.length);
      return { output: { data: [rms > 0.02 ? 0.95 : 0.02] }, stateN: { data: new Float32Array(256) } };
    },
  })},
};
"""


def make_wav() -> bytes:
    """3 speech-like bursts separated by silence (16 kHz mono)."""
    sr = 16000
    plan = [(0.3, 0), (2.2, 1), (0.9, 0), (2.4, 1), (0.9, 0), (2.0, 1), (0.4, 0)]
    frames = bytearray()
    t = 0
    for dur, on in plan:
        for _ in range(int(dur * sr)):
            env = 0.35 * (0.6 + 0.4 * math.sin(2 * math.pi * 3 * t / sr)) if on else 0.0
            v = env * math.sin(2 * math.pi * 220 * t / sr) + env * 0.5 * math.sin(2 * math.pi * 440 * t / sr)
            frames += struct.pack("<h", int(max(-1, min(1, v)) * 32767))
            t += 1
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))
    return buf.getvalue()


def wait_for_port(port, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise RuntimeError(f"server on {port} did not start")


def install_stubs(page):
    page.add_init_script(FAKE_GPU)
    page.route("**/@huggingface/transformers@*", lambda r: r.fulfill(body=FAKE_TRANSFORMERS, content_type="text/javascript", headers={"access-control-allow-origin": "*"}))
    page.route("**/onnxruntime-web@*/**", lambda r: r.fulfill(body=FAKE_ORT, content_type="text/javascript"))
    page.route("**/silero_vad.onnx", lambda r: r.fulfill(body=b"\0" * 16, content_type="application/octet-stream"))


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    wav_path = Path(os.environ.get("TMPDIR", "/tmp")) / "forest-sample.wav"
    wav_path.write_bytes(make_wav())

    server = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT)], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    failures, logs = [], []
    try:
        wait_for_port(PORT)
        with sync_playwright() as p:
            proxy = os.environ.get("HTTPS_PROXY")  # lets Google Fonts load behind a corporate/CI proxy
            browser = p.chromium.launch(headless=True, proxy={"server": proxy, "bypass": "localhost,127.0.0.1"} if proxy else None, args=[
                "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                "--autoplay-policy=no-user-gesture-required",
            ])
            ctx = browser.new_context(viewport={"width": 1100, "height": 900}, device_scale_factor=2,
                                      permissions=["microphone", "clipboard-read", "clipboard-write"],
                                      accept_downloads=True, service_workers="block")
            page = ctx.new_page()
            page.on("console", lambda m: logs.append(f"[{m.type}] {m.text}"))
            page.on("pageerror", lambda e: failures.append(f"page error: {e}"))
            page.on("response", lambda r: r.status >= 400 and logs.append(f"[http {r.status}] {r.url}"))
            install_stubs(page)

            def check(name, fn):
                try:
                    fn()
                    print(f"  ✓ {name}")
                except Exception as e:  # noqa: BLE001
                    failures.append(f"{name}: {e}")
                    print(f"  ✗ {name}: {e}")

            # 1. Reconnaissance: load, wait for networkidle, then for the ready state
            page.goto(BASE + "?task=translate_en")
            page.wait_for_load_state("networkidle")
            expect(page.locator("#statusText")).to_contain_text("準備就緒", timeout=20000)
            page.wait_for_timeout(400)  # let the font swap settle
            page.screenshot(path=str(SHOTS / "01-ready.png"))
            print("Recon: buttons ->", [b.get_attribute("aria-label") or b.inner_text().strip()
                                         for b in page.locator("button").all()])

            check("icon buttons have aria-label", lambda: [
                expect(page.locator(sel)).to_have_attribute("aria-label", __import__("re").compile(".+"))
                for sel in ["#playBtn", "#clearBtn", "#copyBtn", "#downloadBtn", "#srtBtn"]])
            check("status region is aria-live", lambda: expect(page.locator("#statusSection")).to_have_attribute("aria-live", "polite"))
            check("task restored from URL (?task=translate_en)", lambda: expect(page.locator("#promptSelect")).to_have_value("translate_en"))

            # 2. Keyboard shortcut R starts recording -> live meadow + timer
            page.locator("body").click(position={"x": 5, "y": 5})
            page.keyboard.press("r")
            check("R starts recording", lambda: expect(page.locator("#recordBtn")).to_have_attribute("aria-pressed", "true"))
            check("meadow visible while recording", lambda: expect(page.locator("#meadow")).to_be_visible())
            page.wait_for_timeout(2300)
            page.screenshot(path=str(SHOTS / "02-recording-meadow.png"))
            check("timer advances", lambda: expect(page.locator("#recTimer")).not_to_have_text("0:00"))
            page.keyboard.press("r")
            check("R stops recording", lambda: expect(page.locator("#meadow")).to_be_hidden())

            # 3. Upload the sample file and transcribe (translate to English)
            page.set_input_files("#audioFile", str(wav_path))
            expect(page.locator("#statusText")).to_contain_text("音檔已載入", timeout=10000)
            page.locator("#transcribeBtn").click()
            expect(page.locator("#statusText")).to_have_text("轉寫完成", timeout=30000)
            page.locator("#audioPlayer").evaluate("a => a.pause()")
            page.mouse.move(5, 5)
            check("play button shows 播放 after pause", lambda: expect(page.locator("#playBtn")).to_have_attribute("aria-label", "播放"))
            check("3 VAD segments transcribed", lambda: expect(page.locator(".transcript-row")).to_have_count(3))
            check("export buttons enabled", lambda: expect(page.locator("#srtBtn")).to_be_enabled())
            page.screenshot(path=str(SHOTS / "03-transcript.png"))

            # 4. SRT export
            with page.expect_download() as dl:
                page.locator("#srtBtn").click()
            srt = Path(dl.value.path()).read_text(encoding="utf-8")
            print("SRT preview:\n" + "\n".join(srt.splitlines()[:7]))
            check("SRT has numbered cues & timecodes", lambda: (
                srt.startswith("1\n") and " --> " in srt and srt.count(" --> ") == 3) or (_ for _ in ()).throw(AssertionError(srt[:200])))
            expect(page.locator("#toast")).to_contain_text("transcript.srt")

            # 5. Waveform slider is keyboard operable
            page.locator("#waveformSlider").focus()
            page.keyboard.press("Home")
            page.keyboard.press("ArrowRight")
            check("Home + ArrowRight seeks the waveform slider to 0:05", lambda: expect(page.locator("#waveformSlider")).to_have_attribute("aria-valuenow", "5"))

            # 6. Clear has an undo window
            page.locator("#clearBtn").click()
            expect(page.locator("#toastAction")).to_be_visible()
            page.screenshot(path=str(SHOTS / "04-undo-toast.png"))
            page.locator("#toastAction").click()
            check("undo restores transcript", lambda: expect(page.locator(".transcript-row")).to_have_count(3))

            # 7. Dark mode + mobile
            dark = browser.new_context(viewport={"width": 1100, "height": 900}, device_scale_factor=2, color_scheme="dark", service_workers="block")
            dpage = dark.new_page(); install_stubs(dpage)
            dpage.goto(BASE); dpage.wait_for_load_state("networkidle")
            expect(dpage.locator("#statusText")).to_contain_text("準備就緒", timeout=20000)
            dpage.set_input_files("#audioFile", str(wav_path))
            dpage.locator("#transcribeBtn").click()
            expect(dpage.locator("#statusText")).to_have_text("轉寫完成", timeout=30000)
            dpage.locator("#audioPlayer").evaluate("a => a.pause()")
            dpage.mouse.move(5, 5)
            dpage.screenshot(path=str(SHOTS / "05-dark.png"))

            mobile = browser.new_context(**p.devices["iPhone 13"], service_workers="block")
            mpage = mobile.new_page()
            mpage.goto(BASE); mpage.wait_for_load_state("networkidle")
            mpage.screenshot(path=str(SHOTS / "06-mobile-unsupported.png"))
            check("mobile shows an explanation, not a broken app",
                  lambda: expect(mpage.locator("#browserError")).to_be_visible())

            browser.close()
    finally:
        server.terminate()

    errors = [l for l in logs if l.startswith(("[error]", "[http"))]
    print(f"\nconsole errors: {len(errors)}")
    for l in errors:
        print("  ", l)
    print(f"screenshots -> {SHOTS.relative_to(ROOT)}/")
    if failures:
        print("\nFAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
