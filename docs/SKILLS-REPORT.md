# 作業：用 GitHub 上的 Skill 增強「森林語音助理」Web App

- 作品 Repo：https://github.com/yiting901124-jpg/Translate
- 作品網址（Vercel）：https://demo22-lemon.vercel.app
- 作品網址（Hugging Face Space）：https://huggingface.co/spaces/yiting1124/Demo2

「森林語音助理」是一個在瀏覽器內執行的語音轉文字與翻譯 Web App，使用 IBM Granite Speech 5.0 2B、Transformers.js 與 WebGPU。這次從 GitHub 上找了 3 個 Agent Skill，照著它們的做法改善作品的設計、無障礙與測試。

---

## 參考的 Skill

### 1. frontend-design（Anthropic 官方 Skills）
- Repo：https://github.com/anthropics/skills/tree/main/skills/frontend-design
- 簡介：教 AI／設計者做出「有明確個性、不像模板」的前端設計。重點包括：從產品主題本身找視覺語言、慎選字體並訂出字級、**只把大膽的設計用在一個地方**、非使用者觸發的動畫要節制（動畫最好是回應使用者的動作）、尊重 `prefers-reduced-motion`、做完要截圖自我檢討、「出門前拿掉一件配件」。

**我怎麼融入作品**
| Skill 的原則 | 在作品中的做法 |
|---|---|
| 從產品主題找最有代表性的元素當主角 | 新增「**聆聽之森**」：錄音時，輸入卡片中出現一片會隨即時麥克風音量（Web Audio `AnalyserNode` 頻譜）搖擺、長高的草地，音量越大草越高、顏色從綠轉為暖杏色，並顯示錄音計時器 |
| 大膽只用在一處、動畫要回應使用者動作 | 草地只在「按下錄音」後出現，停止就收起；串流輸出時最後一行顯示柔和的游標，代表模型還在寫 |
| 慎選字體，不用預設字 | 全站改用 Google Fonts 的 **Huninn（粉圓體）**，圓潤的繁體中文字型呼應手繪森林風；標題加大並加字距 |
| 拿掉一件配件 | 移除標章（badge）無限上下晃動的動畫 |
| 文字以使用者角度、錯誤訊息要告訴使用者怎麼修 | 「麥克風權限被拒絕」改為「無法使用麥克風。請在網址列左側的權限設定中允許麥克風，或改用『上傳音檔』」；空結果改為具體建議 |
| 做完截圖自我檢討 | 截圖後發現：暫停後按鈕圖示沒更新、進度條轉完不歸零、深色模式 SRT 按鈕邊框看不見 → 已修正 |

### 2. web-design-guidelines（Vercel Labs Agent Skills）
- Repo：https://github.com/vercel-labs/agent-skills/tree/main/skills/web-design-guidelines
- 簡介：依照 Vercel《Web Interface Guidelines》檢查 UI 程式碼，涵蓋無障礙、焦點樣式、表單、動畫、排版、效能、網址狀態、深色模式、i18n、文案等上百條規則，並以 `file:line - 問題` 的格式輸出報告。

**稽核結果（修改前）與修正**
```
index.html  - 播放／清除／複製／下載等「只有圖示」的按鈕沒有 aria-label
index.html  - 裝飾用 SVG 沒有 aria-hidden
index.html  - 狀態文字是非同步更新，卻沒有 aria-live
index.html  - <input type="file" hidden> → 鍵盤使用者無法上傳檔案
index.html  - 波形圖只能用滑鼠點擊跳轉，沒有鍵盤操作
index.html  - "..." → 應為 "…"
index.html  - 缺少 preconnect（cdn.jsdelivr.net、huggingface.co）
index.html  - 缺少跳到主要內容的 skip link；h2 被拿來當副標題（標題層級錯誤）
index.html  - theme-color 沒有對應深色模式；缺少 color-scheme
style.css   - transition: all（4 處）→ 應列出屬性
style.css   - select 使用 outline: none 卻沒有 focus-visible 替代
style.css   - 缺少 touch-action: manipulation
app.js      - 「清除」是破壞性操作，卻立即執行、沒有確認或復原
app.js      - 複製成功只改 title 屬性，螢幕閱讀器與一般使用者都看不到回饋
app.js      - 選擇的任務沒有反映在網址上（無法分享「翻譯成英文」的連結）
app.js      - 轉寫輸出只跳脫 < >，沒有跳脫 &
```
以上全部修正：所有圖示按鈕加 `aria-label`、狀態列 `role="status" aria-live="polite"`、全域 `:focus-visible` 焦點框、波形改成 `role="slider"` 可用方向鍵／Home／End 跳轉、檔案輸入改成「視覺隱藏」並在外框顯示焦點、新增 skip link、**清除後 6 秒內可按「復原」**、複製／下載以 Toast 提示（`aria-live`）、任務同步到網址 `?task=translate_en`、按 **R** 鍵即可開始／停止錄音。

### 3. webapp-testing（Anthropic 官方 Skills）
- Repo：https://github.com/anthropics/skills/tree/main/skills/webapp-testing
- 簡介：用 Python + Playwright 測試本機 Web App 的工具包。做法是：先啟動本機伺服器，再寫原生 Playwright 腳本；等 `networkidle` 後先「偵察」（截圖、列出按鈕）再「動作」；並蒐集 console log、擷取截圖。

**我怎麼融入作品**：新增 `tests/ui_check.py`，照這個流程自動測試整個 App 並產生下方截圖。因為無頭瀏覽器沒有 GPU，也不適合下載 1.4 GB 的模型，測試只替換最重的相依（`navigator.gpu`、Transformers.js、ONNX Runtime、VAD 模型），`index.html / app.js / style.css` 都是真的在跑。測試結果：

```
✓ icon buttons have aria-label            ✓ 3 VAD segments transcribed
✓ status region is aria-live              ✓ export buttons enabled
✓ task restored from URL                  ✓ SRT has numbered cues & timecodes
✓ R starts recording                      ✓ Home + ArrowRight seeks the waveform slider
✓ meadow visible while recording          ✓ undo restores transcript
✓ timer advances                          ✓ mobile shows an explanation, not a broken app
✓ R stops recording                       ✓ play button shows 播放 after pause
console errors: 0 — ALL CHECKS PASSED
```
執行方式：`pip install playwright && python3 tests/ui_check.py`

---

## 其他新增功能
- **下載字幕檔（.srt）**：每段語音的起訖時間直接變成字幕時間軸，可匯入 YouTube／剪輯軟體
- 下載的 .txt 改為每段一行並附時間
- 語音分段模型（`silero_vad.onnx`）載入失敗時不再讓整個 App 出錯，改為自動整段轉寫（Repo 裡目前沒有這個檔案）
- Service Worker 逐一快取檔案，單一檔案缺少不會讓 PWA 安裝失敗
- 錄音檔使用瀏覽器實際的格式（webm/ogg），不再誤標成 wav

## 截圖

| 準備就緒 | 錄音中：聆聽之森 |
|---|---|
| ![](screenshots/01-ready.png) | ![](screenshots/02-recording-meadow.png) |
| **轉寫結果＋字幕 SRT** | **清除後可復原** |
| ![](screenshots/03-transcript.png) | ![](screenshots/04-undo-toast.png) |
| **深色模式** | **手機：清楚說明不支援的原因** |
| ![](screenshots/05-dark.png) | ![](screenshots/06-mobile-unsupported.png) |
