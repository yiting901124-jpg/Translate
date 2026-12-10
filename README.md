---
title: 森林語音助理 · Granite Speech WebGPU
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# 森林語音助理 · Granite Speech WebGPU

吉卜力動畫風格的瀏覽器語音辨識與翻譯示範，使用 IBM Granite Speech 5.0 2B、[Transformers.js](https://huggingface.co/docs/transformers.js) 與 WebGPU 加速。🍃✨

Browser-based speech recognition and translation using IBM Granite Speech 5.0 2B with [Transformers.js](https://huggingface.co/docs/transformers.js) and WebGPU acceleration.

**Your audio and transcription never leave your device.**

## 🌱 Skill 增強（課程作業）

參考 [anthropics/skills · frontend-design](https://github.com/anthropics/skills/tree/main/skills/frontend-design)、[vercel-labs/agent-skills · web-design-guidelines](https://github.com/vercel-labs/agent-skills/tree/main/skills/web-design-guidelines)、[anthropics/skills · webapp-testing](https://github.com/anthropics/skills/tree/main/skills/webapp-testing) 增強本作品：錄音時的「聆聽之森」即時音量草地、SRT 字幕下載、清除可復原、鍵盤操作與無障礙修正、Playwright 自動測試。完整說明與截圖見 [docs/SKILLS-REPORT.md](docs/SKILLS-REPORT.md)。

![](docs/screenshots/03-transcript.png)

## Features

- **Speech-to-Text**: Transcribe audio in multiple languages
- **Translation**: Translate speech to English, French, German, Spanish, Portuguese, or Japanese
- **Voice Activity Detection**: Silero VAD for automatic speech segmentation
- **Punctuation & Capitalization**: Produced natively by the model when prompted
- **Audio Input**: Record from microphone or upload/drag-and-drop audio files
- **Real-time Sync**: Transcript appears synchronized with audio playback
- **Streaming Output**: Partial results displayed as tokens are generated
- **Subtitle Export**: Download the transcript as `.srt` with per-segment timecodes
- **Fully Client-Side**: All processing happens in your browser using WebGPU

## Browser Requirements

- **Chrome 113+** or **Edge 113+** (required for WebGPU)
- Firefox and Safari do not yet have stable WebGPU support

## Quick Start

```bash
git clone git@github.ibm.com:gsaon/granite-speech-webgpu.git
cd granite-speech-webgpu
python3 -m http.server 8080
```

Open http://localhost:8080. Models (~1.4 GB) are downloaded automatically from Hugging Face on first load and cached by the browser.

For non-localhost access, use the HTTPS server:

```bash
python3 serve.py
```

## Architecture

The app uses [Transformers.js v4](https://huggingface.co/docs/transformers.js) to run the full inference pipeline in ~30 lines:

1. `AutoProcessor` handles audio preprocessing (mel spectrogram, frame stacking, normalization)
2. `GraniteSpeechForConditionalGeneration` manages encoder, embeddings, and autoregressive decoding with KV-cache
3. `TextStreamer` provides streaming token output

### Models

| Component | Source | Size | Purpose |
|-----------|--------|------|---------|
| Granite Speech (q4f16) | [ibm-granite/granite-speech-5.0-2b-ONNX](https://huggingface.co/ibm-granite/granite-speech-5.0-2b-ONNX) | ~1.4 GB | Speech recognition & translation |
| Silero VAD | Local | 2.1 MB | Voice activity detection |

### Dependencies (loaded from CDN)

- **Transformers.js 4.3.2**: Model loading, processing, and inference (4.3+ is needed for WebGPU in Safari 26)
- **ONNX Runtime Web 1.24.3**: VAD (WASM)

## Project Structure

```
granite-speech-webgpu/
├── index.html          # Main HTML page
├── app.js              # Main app (Transformers.js v4 inference + UI)
├── vad.js              # Silero VAD integration (ONNX/WASM)
├── style.css           # Styling
├── silero_vad.onnx     # VAD model
└── serve.py            # HTTPS development server
```

## Acknowledgments

- [IBM Granite Speech](https://huggingface.co/ibm-granite/granite-speech-5.0-2b)
- [Transformers.js](https://huggingface.co/docs/transformers.js)
- [ONNX Community](https://huggingface.co/onnx-community)
- [Silero VAD](https://github.com/snakers4/silero-vad)
