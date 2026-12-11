# MOHSEN AI Slideshow Studio

A local-first slideshow maker. You can download the complete repository and run it on your own Windows, Linux, or macOS computer. **A Render or other hosted server is not required.**

## Quick start on Windows

1. Download the repository ZIP: [Download ZIP](https://github.com/shafeghatmohsen097-spec/mohsen-slideshow-ai-server/archive/refs/heads/main.zip)
2. Extract the ZIP to a normal folder.
3. If Node.js 20+ and FFmpeg are not installed, double-click `INSTALL-WINDOWS.bat`.
4. Double-click `START-WINDOWS.bat`.
5. Open [http://localhost:8080](http://localhost:8080) if the browser does not open automatically.
6. Keep the black terminal window open while using the app. Press Ctrl+C in that window to stop it.

The first start installs the Node.js packages automatically. You only need to install them once.

## Windows requirements

- Node.js 20 or newer
- FFmpeg (required for MP4 rendering)
- Internet access for the first dependency installation

The installer uses Windows Package Manager (winget). If winget is unavailable, install [Node.js](https://nodejs.org/) and [FFmpeg](https://ffmpeg.org/download.html) manually, then run `START-WINDOWS.bat`.

## Linux and macOS

Install Node.js 20+ and FFmpeg, then run:

```bash
chmod +x start-linux-macos.sh
./start-linux-macos.sh
```

Open http://localhost:8080.

## AI engines: local or cloud

The user interface and video renderer run on your computer. AI generation is a separate optional component:

### Fully local text generation

1. Install [Ollama](https://ollama.com/).
2. Download a small model, for example: `ollama pull qwen2.5:3b`.
3. Open the `.env` file and set:

```env
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b
```

Ollama must be running while you generate storyboards.

### Fully local image generation

Install a local Stable Diffusion WebUI that exposes its API, enable its API option, then set:

```env
SD_API_URL=http://127.0.0.1:7860
```

Image generation depends on your computer's hardware and the local image model you install.

### Optional Cloudflare Workers AI

You can instead set `CF_ACCOUNT_ID` and `CF_API_TOKEN` in `.env`. The token stays on your computer and must never be committed to GitHub. The included `.gitignore` excludes `.env`.

Copy `.env.example` to `.env` before editing it. Restart the app after changing environment settings.

## What runs locally

- `GET /` — local Persian web interface.
- `GET /api/health` — checks the local API and FFmpeg.
- `POST /api/storyboard` — generates scenes using configured Cloudflare AI or local Ollama.
- `POST /api/generate-image` — generates an image using FLUX.1 Schnell (four inference steps) through configured Cloudflare AI, or a local Stable Diffusion WebUI API.
- `POST /api/render-video` — renders a short MP4 on your computer using FFmpeg.

The MP4 renderer currently creates text-based motion slides. It is **not** a generative text-to-video model and does not automatically place generated scene images inside the MP4.

## Important notes

- "No hosted server" means the app runs locally. A small local Node.js process still needs to run while the browser interface is open.
- MP4 rendering can work locally without any AI account or API key, as long as FFmpeg is installed.
- Text and image generation work without cloud services only after you install and configure the corresponding local AI engines.
- The research/training code in `training/` is experimental and is not loaded by the slideshow app.
- Never upload your personal `.env` file or API tokens to GitHub.
