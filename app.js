/**
 * Granite Speech WebGPU Demo
 * Uses Transformers.js v4 for in-browser speech recognition
 */

import {
    AutoProcessor,
    GraniteSpeechForConditionalGeneration,
    TextStreamer,
    Tensor,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

// Model
const MODEL_ID = 'ibm-granite/granite-speech-5.0-2b-ONNX';

// Audio config
const SAMPLE_RATE = 16000;
const MAX_NEW_TOKENS = 256;

// Task prompts — <|audio|> is expanded by the processor's chat template.
// Granite Speech 5.0 2B produces punctuation and capitalization natively when asked.
const TASK_PROMPTS = {
    'transcribe':   '<|audio|>transcribe the speech with proper punctuation and capitalization.',
    'translate_en': '<|audio|>Translate the speech to English with proper punctuation and capitalization',
    'translate_fr': '<|audio|>Translate the speech to French with proper punctuation and capitalization',
    'translate_de': '<|audio|>Translate the speech to German with proper punctuation and capitalization',
    'translate_es': '<|audio|>Translate the speech to Spanish with proper punctuation and capitalization',
    'translate_pt': '<|audio|>Translate the speech to Portuguese with proper punctuation and capitalization',
    'translate_ja': '<|audio|>Translate the speech to Japanese with proper punctuation and capitalization',
    'translate_it': '<|audio|>Translate the speech to Italian with proper punctuation and capitalization',
    'translate_zh': '<|audio|>Translate the speech to Mandarin with proper punctuation and capitalization',
};

// State
let model = null;
let processor = null;
let isModelLoading = false;
let currentAudioData = null;

// DOM Elements
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const recordBtn = document.getElementById('recordBtn');
const audioFile = document.getElementById('audioFile');
const fileTile = document.querySelector('.file-label');
const inputCard = document.querySelector('.input-card');
const audioPreview = document.getElementById('audioPreview');
const audioPlayer = document.getElementById('audioPlayer');
const playBtn = document.getElementById('playBtn');
const waveformCanvas = document.getElementById('waveformCanvas');
const waveformProgress = document.getElementById('waveformProgress');
const audioTime = document.getElementById('audioTime');
const transcribeSection = document.getElementById('transcribeSection');
const transcribeBtn = document.getElementById('transcribeBtn');
const promptSelect = document.getElementById('promptSelect');
const transcriptCard = document.getElementById('transcriptCard');
const outputText = document.getElementById('outputText');
const copyBtn = document.getElementById('copyBtn');
const downloadBtn = document.getElementById('downloadBtn');
const clearBtn = document.getElementById('clearBtn');
const progressSection = document.getElementById('progressSection');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const vadCheckbox = document.getElementById('vadCheckbox');
const gpuInfo = document.getElementById('gpuInfo');
const srtBtn = document.getElementById('srtBtn');
const progressBar = document.getElementById('progressBar');
const waveformSlider = document.getElementById('waveformSlider');
const meadow = document.getElementById('meadow');
const meadowCanvas = document.getElementById('meadowCanvas');
const recTimer = document.getElementById('recTimer');
const toast = document.getElementById('toast');
const toastText = document.getElementById('toastText');
const toastAction = document.getElementById('toastAction');

// Finished segments of the last run: [{ start, end, text }] (seconds) — used for TXT / SRT export
let transcriptSegments = [];
let vadAvailable = true;

// Recording state
let mediaRecorder = null;
let audioChunks = [];
let transcriptionAborted = false;

// Utility functions
function setStatus(status, message) {
    statusDot.className = `status-dot ${status}`;
    statusText.textContent = message;
}

function showProgress(show) {
    progressSection.style.display = show ? 'block' : 'none';
}

function updateProgress(progress, text) {
    progressFill.style.width = `${progress}%`;
    progressBar.setAttribute('aria-valuenow', String(Math.round(progress)));
    progressText.textContent = text;
}

function escapeHtml(str) {
    return str.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

// ---------- Toast with optional undo ([web-design-guidelines]: aria-live + undo for destructive actions) ----------
let toastTimer = null;
function showToast(message, { actionLabel, onAction, duration = 2600 } = {}) {
    clearTimeout(toastTimer);
    toastText.textContent = message;
    toast.hidden = false;
    toast.classList.add('show');
    if (actionLabel && onAction) {
        toastAction.textContent = actionLabel;
        toastAction.hidden = false;
        toastAction.onclick = () => { onAction(); hideToast(); };
    } else {
        toastAction.hidden = true;
        toastAction.onclick = null;
    }
    toastTimer = setTimeout(hideToast, duration);
}
function hideToast() {
    toast.classList.remove('show');
    toastTimer = setTimeout(() => { toast.hidden = true; }, 250);
}

// ---------- URL reflects state ([web-design-guidelines]): ?task=translate_en ----------
function restoreTaskFromUrl() {
    const task = new URLSearchParams(location.search).get('task');
    if (task && TASK_PROMPTS[task]) promptSelect.value = task;
}
function syncTaskToUrl() {
    const url = new URL(location.href);
    if (promptSelect.value === 'transcribe') url.searchParams.delete('task');
    else url.searchParams.set('task', promptSelect.value);
    history.replaceState(null, '', url);
}

// Check WebGPU support
async function checkWebGPU() {
    if (!navigator.gpu) {
        gpuInfo.textContent = '不支援 WebGPU，請使用 Chrome 113+ 或 Edge 113+';
        gpuInfo.style.color = '#e74c3c';
        return false;
    }

    try {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
            gpuInfo.textContent = '找不到可用的 WebGPU 適配器';
            gpuInfo.style.color = '#f39c12';
            return false;
        }

        return true;
    } catch (e) {
        console.error('WebGPU error:', e);
        gpuInfo.textContent = `WebGPU 錯誤：${e.message || e}`;
        gpuInfo.style.color = '#e74c3c';
        return false;
    }
}

// Initialize models using Transformers.js v4
async function initModels() {
    if (isModelLoading) return;
    isModelLoading = true;

    setStatus('loading', '正在載入處理器…');

    try {
        await checkWebGPU();

        processor = await AutoProcessor.from_pretrained(MODEL_ID);

        setStatus('loading', '正在下載模型…');
        progressFill.style.width = '0%';
        let lastProgressUpdate = 0;
        const fileProgress = {};
        model = await GraniteSpeechForConditionalGeneration.from_pretrained(MODEL_ID, {
            dtype: {
                audio_encoder: 'q4',
                embed_tokens: 'q4f16',
                decoder_model_merged: 'q4f16',
            },
            device: 'webgpu',
            progress_callback: (progress) => {
                if (progress.status === 'progress' && progress.total) {
                    fileProgress[progress.file] = { loaded: progress.loaded, total: progress.total };
                    const now = performance.now();
                    if (now - lastProgressUpdate < 100) return;
                    lastProgressUpdate = now;
                    let totalLoaded = 0, totalSize = 0;
                    for (const f of Object.values(fileProgress)) {
                        totalLoaded += f.loaded;
                        totalSize += f.total;
                    }
                    const pct = totalSize > 0 ? (totalLoaded / totalSize) * 100 : 0;
                    progressFill.style.width = `${pct}%`;
                    const mb = (totalLoaded / 1e6).toFixed(0);
                    const totalMb = (totalSize / 1e6).toFixed(0);
                    setStatus('loading', `正在下載模型… ${mb} / ${totalMb} MB`);
                }
            },
        });

        // TEMP: tolerate token/feature count mismatches from the onnx-community
        // 2B encoder export (4.1 and the 5.0 conversion derived from it) by truncating/padding encoder features to match
        // the reserved token slots. Remove once upstream export + PR #1685 ship.
        const _origMerge = model._merge_input_ids_with_audio_features.bind(model);
        const patchedMerge = function(kwargs) {
            if (!kwargs?.audio_features) return _origMerge(kwargs);
            const audio_token_id = this.config.ignore_index
                ?? this.config.audio_token_id
                ?? this.config.audio_token_index;
            const ids = kwargs.input_ids.tolist().flat();
            const n_tokens = ids.filter(x => Number(x) === Number(audio_token_id)).length;
            const hidden = kwargs.audio_features.dims.at(-1);
            let n_features = 1;
            for (let i = 0; i < kwargs.audio_features.dims.length - 1; i++) {
                n_features *= kwargs.audio_features.dims[i];
            }
            if (n_features === n_tokens) return _origMerge(kwargs);

            console.warn(`[shim] audio features/tokens mismatch: features=${n_features}, tokens=${n_tokens}, adjusting`);
            const flat = kwargs.audio_features.view(-1, hidden);
            const src = flat.data;
            let dst;
            if (n_features > n_tokens) {
                dst = src.slice(0, n_tokens * hidden);
            } else {
                dst = new src.constructor(n_tokens * hidden);
                if (n_features > 0) {
                    dst.set(src);
                    const lastStart = (n_features - 1) * hidden;
                    const lastVec = src.subarray(lastStart, lastStart + hidden);
                    for (let i = n_features; i < n_tokens; i++) {
                        dst.set(lastVec, i * hidden);
                    }
                }
            }
            return _origMerge({
                ...kwargs,
                audio_features: new Tensor(flat.type, dst, [n_tokens, hidden]),
            });
        };
        model._merge_input_ids_with_audio_features = patchedMerge;
        Object.getPrototypeOf(model)._merge_input_ids_with_audio_features = patchedMerge;

        setStatus('loading', '正在載入語音偵測模型…');
        try {
            await loadVAD();
        } catch (vadError) {
            // VAD is optional: fall back to transcribing the whole clip as one segment
            console.warn('VAD unavailable, falling back to single segment:', vadError);
            vadAvailable = false;
            vadCheckbox.checked = false;
            vadCheckbox.disabled = true;
            vadCheckbox.closest('label').title = '語音分段模型載入失敗，將整段音檔一次轉寫';
        }

        progressFill.style.width = '0%';
        setStatus('ready', '準備就緒 - 請錄音或上傳音檔');
        enableControls(true);

    } catch (error) {
        console.error('Model loading failed:', error);
        console.error('Error stack:', error?.stack);
        const errorMsg = error?.message || error?.toString() || 'Unknown error';
        setStatus('error', `錯誤：${errorMsg}`);
        progressFill.style.width = '0%';
        isModelLoading = false;
    }
}

function enableControls(enabled) {
    recordBtn.disabled = !enabled;
    audioFile.disabled = !enabled;
}

// Transcribe a single audio segment and return the text
async function transcribeSegment(audioSegment, onPartialResult) {
    // Build prompt using chat template
    const taskKey = promptSelect.value;
    const content = TASK_PROMPTS[taskKey] || TASK_PROMPTS['transcribe'];
    const messages = [{ role: 'user', content }];

    const text = processor.tokenizer.apply_chat_template(messages, {
        add_generation_prompt: true,
        tokenize: false,
    });

    // Process text + audio into model inputs
    const inputs = await processor(text, audioSegment, { sampling_rate: SAMPLE_RATE });

    // Streaming via TextStreamer
    let accumulated = '';
    const streamer = new TextStreamer(processor.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (chunk) => {
            accumulated += chunk.replace(/"/g, '');
            if (onPartialResult) {
                onPartialResult(accumulated);
            }
        },
    });

    // Generate
    await model.generate({
        ...inputs,
        max_new_tokens: MAX_NEW_TOKENS,
        streamer,
    });

    return accumulated;
}

// Wait until audio playback reaches a specific time
function waitForPlaybackTime(targetTime) {
    return new Promise((resolve) => {
        const check = () => {
            if (audioPlayer.paused || audioPlayer.currentTime >= targetTime) {
                resolve();
            } else {
                requestAnimationFrame(check);
            }
        };
        check();
    });
}

// Run inference with segmentation and audio sync
async function transcribe() {
    if (!model || !processor || !currentAudioData) {
        setStatus('error', '模型或音檔尚未準備好');
        return;
    }

    setStatus('processing', '正在處理音檔…');
    transcribeBtn.disabled = true;
    transcriptionAborted = false;
    transcriptSegments = [];
    setExportEnabled(false);
    outputText.textContent = '';
    transcriptCard.style.display = 'block';
    showProgress(true);

    try {
        // Get speech segments using VAD, or treat entire audio as one segment
        let segments;
        if (vadCheckbox.checked && vadAvailable) {
            updateProgress(5, '正在偵測語音段落…');
            segments = await getSpeechSegments(currentAudioData, SAMPLE_RATE);
            console.log(`VAD found ${segments.length} segment(s)`);
        } else {
            segments = [{ start: 0, end: currentAudioData.length / SAMPLE_RATE }];
        }

        // Start audio playback immediately
        audioPlayer.currentTime = 0;
        audioPlayer.play();
        setPlayIcon(true);
        const playbackStartTime = performance.now() / 1000;

        // Process and display segments in sync with audio
        const displayedResults = [];
        const totalSegments = segments.length;

        for (let segIdx = 0; segIdx < totalSegments; segIdx++) {
            if (transcriptionAborted) break;

            const seg = segments[segIdx];

            // Update progress bar
            const segProgress = ((segIdx + 1) / totalSegments) * 100;
            updateProgress(segProgress, '');

            // Wait for audio to reach this segment's start time
            const elapsed = (performance.now() / 1000) - playbackStartTime;
            const waitTime = seg.start - elapsed;
            if (waitTime > 0) {
                await new Promise(resolve => setTimeout(resolve, waitTime * 1000));
            }

            setStatus('processing', `段落 ${segIdx + 1}/${totalSegments}`);

            // Extract and transcribe this segment
            const startSample = Math.floor(seg.start * SAMPLE_RATE);
            const endSample = Math.floor(seg.end * SAMPLE_RATE);
            const audioSegment = currentAudioData.slice(startSample, endSample);

            const timestamp = formatTimestamp(seg.start);
            const makeRow = (ts, text) => `<div class="transcript-row"><span class="timestamp">${ts}</span><span class="transcript-text">${text}</span></div>`;
            const isLive = (html) => html.replace('class="transcript-row"', 'class="transcript-row is-live"');

            // Transcribe with streaming display
            const segmentText = await transcribeSegment(audioSegment, (partial) => {
                const rows = [...displayedResults, isLive(makeRow(timestamp, escapeHtml(partial)))];
                outputText.innerHTML = rows.join('');
                outputText.scrollTop = outputText.scrollHeight;
            });

            if (segmentText.trim()) {
                displayedResults.push(makeRow(timestamp, escapeHtml(segmentText.trim())));
                transcriptSegments.push({ start: seg.start, end: seg.end, text: segmentText.trim() });
                outputText.innerHTML = displayedResults.join('');
                outputText.scrollTop = outputText.scrollHeight;
            }
        }

        // Final output
        if (displayedResults.length === 0) {
            outputText.innerHTML = '<p class="empty-state">這段音檔裡沒有聽到說話聲。換一段更清楚的錄音，或關掉「自動語音分段」再試一次。</p>';
        } else if (!transcriptionAborted) {
            // In case the last row was left mid-stream
            outputText.innerHTML = displayedResults.join('');
        }
        setExportEnabled(transcriptSegments.length > 0);

        showProgress(false);
        updateProgress(0, '');
        setStatus('ready', '轉寫完成');

    } catch (error) {
        console.error('Transcription failed:', error);
        setStatus('error', `轉寫失敗：${error.message}。請重新整理頁面後再試一次。`);
        showProgress(false);
    }

    transcribeBtn.disabled = false;
}

// Audio recording
let isRecording = false;

function toggleRecording() {
    if (isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];
        startMeadow(stream);

        mediaRecorder.ondataavailable = (event) => {
            audioChunks.push(event.data);
        };

        mediaRecorder.onstop = async () => {
            stopMeadow();
            const audioBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType || 'audio/webm' });
            const audioUrl = URL.createObjectURL(audioBlob);
            audioPlayer.src = audioUrl;
            audioPreview.style.display = 'flex';
            transcribeSection.style.display = 'flex';

            await processAudioBlob(audioBlob);
            drawWaveform();
            updateAudioTime();
            stream.getTracks().forEach(track => track.stop());
        };

        mediaRecorder.start();
        isRecording = true;
        setStatus('recording', '錄音中…');

        // Update button UI
        recordBtn.querySelector('.mic-icon').style.display = 'none';
        recordBtn.querySelector('.stop-icon').style.display = 'block';
        recordBtn.querySelector('.tile-label').textContent = '停止錄音';
        recordBtn.setAttribute('aria-pressed', 'true');
        recordBtn.classList.add('recording');

    } catch (error) {
        console.error('Recording failed:', error);
        setStatus('error', '無法使用麥克風。請在網址列左側的權限設定中允許麥克風，或改用「上傳音檔」。');
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        isRecording = false;
        setStatus('ready', '錄音已停止 - 請按「開始轉寫」');

        // Update button UI
        recordBtn.querySelector('.mic-icon').style.display = 'block';
        recordBtn.querySelector('.stop-icon').style.display = 'none';
        recordBtn.querySelector('.tile-label').textContent = '開始錄音';
        recordBtn.setAttribute('aria-pressed', 'false');
        recordBtn.classList.remove('recording');
    }
}

// Process audio file/blob
async function processAudioBlob(blob) {
    try {
        const arrayBuffer = await blob.arrayBuffer();
        const audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
        const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);

        // Convert to mono Float32Array
        let audioData;
        if (audioBuffer.numberOfChannels > 1) {
            const left = audioBuffer.getChannelData(0);
            const right = audioBuffer.getChannelData(1);
            audioData = new Float32Array(left.length);
            for (let i = 0; i < left.length; i++) {
                audioData[i] = (left[i] + right[i]) / 2;
            }
        } else {
            audioData = audioBuffer.getChannelData(0);
        }

        // Resample if needed
        if (audioBuffer.sampleRate !== SAMPLE_RATE) {
            audioData = resample(audioData, audioBuffer.sampleRate, SAMPLE_RATE);
        }

        currentAudioData = audioData;
        transcribeBtn.disabled = false;

    } catch (error) {
        console.error('Audio processing failed:', error);
        setStatus('error', '無法讀取這個音檔。請改用 WAV、MP3、M4A 或 WebM 格式。');
    }
}

// Simple linear resampling
function resample(audioData, fromRate, toRate) {
    const ratio = fromRate / toRate;
    const newLength = Math.round(audioData.length / ratio);
    const result = new Float32Array(newLength);

    for (let i = 0; i < newLength; i++) {
        const srcIndex = i * ratio;
        const srcIndexFloor = Math.floor(srcIndex);
        const srcIndexCeil = Math.min(srcIndexFloor + 1, audioData.length - 1);
        const t = srcIndex - srcIndexFloor;
        result[i] = audioData[srcIndexFloor] * (1 - t) + audioData[srcIndexCeil] * t;
    }

    return result;
}

// Handle file upload
async function handleFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    await loadAudioFile(file);
}

// Handle dropped files
async function handleFileDrop(event) {
    event.preventDefault();
    inputCard.classList.remove('drag-over');

    const file = event.dataTransfer.files[0];
    if (audioFile.disabled) return; // models still loading
    if (!file || !file.type.startsWith('audio/')) {
        setStatus('error', '拖進來的不是音檔。請拖入 WAV、MP3、M4A 等音訊檔案。');
        return;
    }
    await loadAudioFile(file);
}

// Common file loading logic
async function loadAudioFile(file) {
    setStatus('processing', '正在處理音檔…');

    const audioUrl = URL.createObjectURL(file);
    audioPlayer.src = audioUrl;
    audioPreview.style.display = 'flex';
    transcribeSection.style.display = 'flex';

    await processAudioBlob(file);
    drawWaveform();
    updateAudioTime();
    setStatus('ready', '音檔已載入 - 請按「開始轉寫」');
}

// Draw waveform visualization
function drawWaveform() {
    if (!currentAudioData) return;

    const canvas = waveformCanvas;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;

    // Set canvas size
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const centerY = height / 2;

    // Downsample audio data for visualization
    const samples = currentAudioData;
    const barCount = Math.floor(width / 3);
    const samplesPerBar = Math.floor(samples.length / barCount);

    // Calculate bar amplitudes
    const barAmplitudes = [];
    for (let i = 0; i < barCount; i++) {
        let sum = 0;
        const start = i * samplesPerBar;
        for (let j = 0; j < samplesPerBar; j++) {
            sum += Math.abs(samples[start + j] || 0);
        }
        barAmplitudes.push(sum / samplesPerBar);
    }

    // Find max amplitude for normalization
    const maxAmp = Math.max(...barAmplitudes, 0.01);

    // Get color based on color scheme
    const isDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
    ctx.fillStyle = isDark ? '#64748b' : '#cbd5e1';

    // Draw bars normalized to fill height
    for (let i = 0; i < barCount; i++) {
        const normalized = barAmplitudes[i] / maxAmp;
        const barHeight = Math.max(2, normalized * height * 0.9);

        ctx.fillRect(i * 3, centerY - barHeight / 2, 2, barHeight);
    }
}

// Format time as M:SS
function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}

// Update audio time display
function updateAudioTime() {
    const current = audioPlayer.currentTime || 0;
    const duration = audioPlayer.duration || 0;
    if (duration > 0) {
        audioTime.textContent = `${formatTime(current)} / ${formatTime(duration)}`;
        waveformProgress.style.width = `${(current / duration) * 100}%`;
        waveformSlider.setAttribute('aria-valuemax', String(Math.round(duration)));
        waveformSlider.setAttribute('aria-valuenow', String(Math.round(current)));
        waveformSlider.setAttribute('aria-valuetext', `${formatTime(current)} / ${formatTime(duration)}`);
    } else {
        audioTime.textContent = formatTime(currentAudioData ? currentAudioData.length / SAMPLE_RATE : 0);
    }
}

function setPlayIcon(playing) {
    playBtn.querySelector('.play-icon').style.display = playing ? 'none' : 'block';
    playBtn.querySelector('.pause-icon').style.display = playing ? 'block' : 'none';
    playBtn.setAttribute('aria-label', playing ? '暫停' : '播放');
}

// Toggle play/pause
function togglePlayback() {
    if (audioPlayer.paused) {
        audioPlayer.play();
        setPlayIcon(true);
    } else {
        audioPlayer.pause();
        setPlayIcon(false);
        // Stop transcription if running
        if (!transcriptionAborted && transcribeBtn.disabled) {
            transcriptionAborted = true;
            showProgress(false);
            setStatus('ready', '轉寫已停止');
            transcribeBtn.disabled = false;
        }
    }
}

// Seek in audio
function seekAudio(event) {
    const rect = waveformCanvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const percent = x / rect.width;
    audioPlayer.currentTime = percent * audioPlayer.duration;
    updateAudioTime();
}

// Copy to clipboard
async function copyToClipboard() {
    try {
        await navigator.clipboard.writeText(transcriptAsText());
        showToast('已複製文字');
    } catch (error) {
        console.error('Copy failed:', error);
        showToast('無法複製。請選取文字後按 Ctrl+C。');
    }
}

function transcriptAsText() {
    if (transcriptSegments.length) {
        return transcriptSegments.map((seg) => `[${formatTimestamp(seg.start)}] ${seg.text}`).join('\n');
    }
    return outputText.innerText.trim();
}

// SubRip timestamp: HH:MM:SS,mmm
function srtTime(seconds) {
    const ms = Math.max(0, Math.round(seconds * 1000));
    const pad = (n, w = 2) => String(n).padStart(w, '0');
    return `${pad(Math.floor(ms / 3600000))}:${pad(Math.floor(ms / 60000) % 60)}:${pad(Math.floor(ms / 1000) % 60)},${pad(ms % 1000, 3)}`;
}

function transcriptAsSrt() {
    return transcriptSegments.map((seg, i) =>
        `${i + 1}\n${srtTime(seg.start)} --> ${srtTime(seg.end)}\n${seg.text}\n`
    ).join('\n');
}

function saveFile(content, filename, type) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function downloadTranscript() {
    const text = transcriptAsText();
    if (!text) return;
    saveFile(text, 'transcript.txt', 'text/plain;charset=utf-8');
    showToast('已下載 transcript.txt');
}

function downloadSrt() {
    if (!transcriptSegments.length) return;
    saveFile(transcriptAsSrt(), 'transcript.srt', 'application/x-subrip;charset=utf-8');
    showToast('已下載字幕檔 transcript.srt');
}

function setExportEnabled(enabled) {
    copyBtn.disabled = !enabled;
    downloadBtn.disabled = !enabled;
    srtBtn.disabled = !enabled;
}

function clearAudio() {
    // Keep a snapshot so the user can undo within the toast window
    const snapshot = {
        audioData: currentAudioData,
        src: audioPlayer.src,
        html: outputText.innerHTML,
        segments: transcriptSegments,
        transcriptVisible: transcriptCard.style.display !== 'none',
    };
    if (!snapshot.audioData) return;
    transcriptionAborted = true;
    setPlayIcon(false);

    // Stop any playback
    audioPlayer.pause();
    audioPlayer.removeAttribute('src');

    // Reset audio state
    currentAudioData = null;

    // Hide audio player and transcribe section
    audioPreview.style.display = 'none';
    transcribeSection.style.display = 'none';

    // Clear transcript
    transcriptCard.style.display = 'none';
    outputText.textContent = '';

    // Reset waveform
    waveformProgress.style.width = '0%';
    const ctx = waveformCanvas.getContext('2d');
    ctx.clearRect(0, 0, waveformCanvas.width, waveformCanvas.height);

    updateProgress(0, '');

    // Reset time display
    audioTime.textContent = '0:00';

    // Reset buttons
    transcribeBtn.disabled = true;

    // Reset file input
    audioFile.value = '';

    // Update status
    setStatus('ready', '準備就緒 - 請錄音或上傳音檔');
    showToast('已移除音檔', {
        actionLabel: '復原',
        duration: 6000,
        onAction: () => restoreAudio(snapshot),
    });
}

function restoreAudio(snapshot) {
    currentAudioData = snapshot.audioData;
    audioPlayer.src = snapshot.src;
    audioPreview.style.display = 'flex';
    transcribeSection.style.display = 'flex';
    transcribeBtn.disabled = !model;
    transcriptSegments = snapshot.segments;
    outputText.innerHTML = snapshot.html;
    transcriptCard.style.display = snapshot.transcriptVisible ? 'block' : 'none';
    setExportEnabled(transcriptSegments.length > 0);
    drawWaveform();
    updateAudioTime();
    setStatus('ready', '已復原音檔');
}

// ---------- Live "meadow" while recording ([frontend-design]: motion that answers the user's action) ----------
let meadowCtx = null;
let meadowRaf = null;
let meadowStartedAt = 0;
let meadowAudioCtx = null;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

function startMeadow(stream) {
    meadow.hidden = false;
    meadowStartedAt = performance.now();
    recTimer.textContent = '0:00';
    try {
        meadowAudioCtx = new AudioContext();
        const source = meadowAudioCtx.createMediaStreamSource(stream);
        const analyser = meadowAudioCtx.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.75;
        source.connect(analyser);
        meadowCtx = analyser;
    } catch (e) {
        console.warn('Analyser unavailable:', e);
        meadowCtx = null;
    }
    const bins = meadowCtx ? new Uint8Array(meadowCtx.frequencyBinCount) : null;
    const tick = () => {
        recTimer.textContent = formatTime((performance.now() - meadowStartedAt) / 1000);
        if (bins) meadowCtx.getByteFrequencyData(bins);
        drawMeadow(bins);
        meadowRaf = requestAnimationFrame(tick);
    };
    tick();
}

function stopMeadow() {
    cancelAnimationFrame(meadowRaf);
    meadowRaf = null;
    meadowCtx = null;
    meadowAudioCtx?.close();
    meadowAudioCtx = null;
    meadow.hidden = true;
}

// Grass blades whose height follows the voice spectrum and that lean a little with time
function drawMeadow(bins) {
    const canvas = meadowCanvas;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const dark = window.matchMedia('(prefers-color-scheme: dark)').matches;
    const blades = Math.max(24, Math.floor(w / 9));
    const t = performance.now() / 1000;
    for (let i = 0; i < blades; i++) {
        // voice energy concentrates in the lower bins — sample the first ~60%
        const level = bins ? bins[Math.floor((i / blades) * bins.length * 0.6)] / 255 : 0;
        const base = 0.16 + 0.08 * Math.sin(i * 1.7);           // resting meadow
        const bladeH = h * Math.min(0.96, base + level * 0.85);
        const sway = reduceMotion.matches ? 0 : Math.sin(t * 2.2 + i * 0.45) * (2 + level * 7);
        const x = (i + 0.5) * (w / blades);
        const hue = 128 - level * 70;                             // green → warm amber as you speak louder
        ctx.strokeStyle = `hsl(${hue} ${dark ? 38 : 34}% ${dark ? 58 - level * 8 : 42 + level * 8}%)`;
        ctx.lineWidth = 3;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(x, h);
        ctx.quadraticCurveTo(x, h - bladeH * 0.55, x + sway, h - bladeH);
        ctx.stroke();
    }
}

// ---------- Keyboard support ----------
function isTypingTarget(el) {
    return el && (el.tagName === 'INPUT' && el.type !== 'checkbox' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable);
}

document.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || isTypingTarget(document.activeElement)) return;
    if ((e.key === 'r' || e.key === 'R') && !recordBtn.disabled) {
        e.preventDefault();
        toggleRecording();
    }
});

// Waveform is a role="slider": arrows seek ±5 s, Home/End jump
waveformSlider.addEventListener('keydown', (e) => {
    const duration = audioPlayer.duration;
    if (!duration) return;
    const step = { ArrowRight: 5, ArrowUp: 5, ArrowLeft: -5, ArrowDown: -5 }[e.key];
    if (step !== undefined) {
        audioPlayer.currentTime = Math.min(duration, Math.max(0, audioPlayer.currentTime + step));
    } else if (e.key === 'Home') {
        audioPlayer.currentTime = 0;
    } else if (e.key === 'End') {
        audioPlayer.currentTime = duration;
    } else if (e.key === ' ' || e.key === 'Enter') {
        togglePlayback();
    } else {
        return;
    }
    e.preventDefault();
    updateAudioTime();
});

// Event listeners
recordBtn.addEventListener('click', toggleRecording);
audioFile.addEventListener('change', handleFileUpload);

// Audio player controls
playBtn.addEventListener('click', togglePlayback);
waveformCanvas.addEventListener('click', seekAudio);
audioPlayer.addEventListener('timeupdate', updateAudioTime);
// Keep the play/pause icon honest even when playback is paused elsewhere (media keys, end of transcription)
audioPlayer.addEventListener('play', () => setPlayIcon(true));
audioPlayer.addEventListener('pause', () => setPlayIcon(false));
audioPlayer.addEventListener('ended', () => {
    setPlayIcon(false);
    waveformProgress.style.width = '0%';
});

// Redraw waveform on resize
window.addEventListener('resize', drawWaveform);
transcribeBtn.addEventListener('click', transcribe);
copyBtn.addEventListener('click', copyToClipboard);
downloadBtn.addEventListener('click', downloadTranscript);
srtBtn.addEventListener('click', downloadSrt);
promptSelect.addEventListener('change', syncTaskToUrl);
restoreTaskFromUrl();
setExportEnabled(false);
clearBtn.addEventListener('click', clearAudio);

// Drag and drop on input card
inputCard.addEventListener('dragover', (e) => {
    e.preventDefault();
    inputCard.classList.add('drag-over');
});
inputCard.addEventListener('dragleave', (e) => {
    e.preventDefault();
    inputCard.classList.remove('drag-over');
});
inputCard.addEventListener('drop', handleFileDrop);

// Initialize on load
window.addEventListener('load', initModels);
