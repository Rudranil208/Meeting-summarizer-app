# Local AI Audio Summarizer

A small full-stack application that turns a short meeting recording into a transcript and concise summary. It runs **OpenAI Whisper** and **Facebook BART-large-CNN** on the local computer—there are no paid AI APIs, API keys, accounts, databases, or cloud services.

## How it works

1. The React frontend uploads an MP3, WAV, M4A, or OGG file to `POST /summarize`.
2. The FastAPI backend validates and temporarily saves the upload.
3. FFmpeg converts the audio to a 16 kHz mono WAV, then local Whisper (`tiny` by default) produces a transcript.
4. Local BART-large-CNN creates a fuller summary. Long transcripts are split into BART-safe chunks; each is summarized, then those summaries are summarized once more.
5. A conservative local extractor identifies explicitly stated action items, decisions, and risks. It returns original transcript sentences rather than inventing details.
6. The endpoint returns JSON and removes all temporary audio files.

Models are downloaded once from their public model repositories on the first request and cached by Whisper/Transformers on your computer. Later requests load the cached copies. No API key is required. The initial model downloads are large, especially BART-large-CNN, so allow a few minutes and several GB of free disk space.

## Speed note

The app is tuned for quick results from short recordings: it uses Whisper's fast `tiny` model, greedy Whisper decoding, and low-beam BART decoding. After the first model download/load, short clips can often finish in under a minute on a reasonably modern computer. That time cannot be guaranteed: it depends on the recording length, CPU/GPU, and available memory. The first request will be slower because it must download and load the models.

For the fastest results, use clips under roughly 5 minutes, close other CPU-heavy programs, and keep the backend running so models remain loaded in memory. The tradeoff is slightly lower transcription/summarization quality than using Whisper `base`/`small` and a larger BART beam search.

Fifteen-minute recordings are supported: Whisper transcribes them first, then BART summarizes the resulting transcript in multiple safe-sized chunks. They will normally take longer than one minute to process, even with a GPU. The upload limit is 250 MB to accommodate typical 15-minute WAV, MP3, M4A, and OGG recordings.

## Prerequisites

- Python 3.10 or 3.11 recommended
- Node.js 18+ and npm
- FFmpeg available on your `PATH`
- Internet only for the one-time model/package downloads; inference itself is local

### Install FFmpeg

**Windows (winget):**

```powershell
winget install Gyan.FFmpeg
```

Close and reopen PowerShell, then confirm it is available:

```powershell
ffmpeg -version
```

Alternatively, download a build from [ffmpeg.org](https://ffmpeg.org/download.html), extract it, and add its `bin` directory to `PATH`.

**macOS:** `brew install ffmpeg`  
**Ubuntu/Debian:** `sudo apt update && sudo apt install ffmpeg`

## Setup and run

Open two terminals at the project root.

### 1. Backend

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn main:app --reload
```

On macOS/Linux, activate the environment with `source .venv/bin/activate` instead. The backend starts at `http://127.0.0.1:8000`; check `http://127.0.0.1:8000/health` for `{"status":"ok"}`.

PyTorch installs its default CPU build through `requirements.txt`. This is the simplest option and works without a GPU. To use an NVIDIA GPU, install the matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before installing the remaining requirements.

### NVIDIA GPU setup (RTX 3050)

The backend automatically uses CUDA for both Whisper and BART when it detects a CUDA-enabled PyTorch installation. It otherwise falls back to CPU.

1. Install the latest NVIDIA driver for your RTX 3050.
2. After activating `backend/.venv`, install the CUDA build of PyTorch **before** installing `requirements.txt`. Select **Windows → Pip → CUDA** in the [official PyTorch installer](https://pytorch.org/get-started/locally/) and run its command. For example, a current CUDA 12.8 build uses:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
   ```

3. Install the remaining dependencies and check that CUDA is detected:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
   ```

The check should print `True` followed by your RTX 3050 model name. If it prints `False`, update the NVIDIA driver and rerun the official PyTorch installer command. You do not need to install the full CUDA Toolkit separately for the PyTorch wheel.

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL Vite prints (normally `http://localhost:5173`). Select an audio file and choose **Summarize**. The first request takes longer because it downloads and loads both models.

## API example

With the backend running:

```powershell
curl.exe -X POST http://127.0.0.1:8000/summarize -F "file=@C:\path\to\meeting.mp3"
```

Example response:

```json
{
  "transcript": "We agreed to finish the prototype by Friday and review the budget next week.",
  "summary": "The team agreed to complete the prototype by Friday and review the budget next week.",
  "insights": {
    "action_items": ["We agreed to finish the prototype by Friday and review the budget next week."],
    "decisions": ["We agreed to finish the prototype by Friday and review the budget next week."],
    "risks_and_blockers": []
  }
}
```

## Local testing checklist

1. Run `ffmpeg -version` and `GET /health` successfully.
2. Upload a short WAV or MP3 containing clear speech through the browser.
3. Confirm the page displays both a transcript and summary.
4. Try a `.txt` file to verify the frontend/backend show an unsupported-type error.
5. Stop the backend and submit a file to verify the frontend shows a connection error.

## Project structure

```text
backend/
  main.py                    FastAPI endpoint and upload cleanup
  services/transcription.py  FFmpeg conversion + local Whisper
  services/summarization.py  Local BART chunking + summarization
  requirements.txt
frontend/
  src/App.jsx                Upload/results UI
  src/styles.css
  package.json
```
