# Mohsen CPU Video Engine

A lightweight Node.js API designed for Docker deployment on Render.

## What works on a small CPU instance

- `GET /` — service information.
- `GET /api/health` — checks the API and FFmpeg availability.
- `POST /api/render-video` — renders a short 480x854 MP4 from 2–6 text scenes using FFmpeg on CPU.

The renderer creates template-based motion slides. It is **not** a generative text-to-video model and does not generate AI images.

## Optional external engines

- `OLLAMA_URL` and `OLLAMA_MODEL` enable the storyboard endpoint when a separately hosted Ollama server is reachable.
- `SD_API_URL` enables image generation when a separately hosted Stable Diffusion WebUI API is reachable.
- These services are not included in the free Render container.

## Render deployment

- Runtime: Docker
- Branch: `main`
- Region: Oregon (or the region nearest your users)
- Root Directory: leave empty
- Instance: Free
- Environment variables: none required for the CPU renderer

After deployment, test `/api/health`.

## Render a video

Send JSON to `POST /api/render-video`:

```json
{
  "scenes": [
    { "title": "The Beginning", "description": "A new idea takes shape" },
    { "title": "The Process", "description": "Scenes move into place" },
    { "title": "The Result", "description": "A finished story" }
  ]
}
```

The response is an MP4 file. The endpoint limits requests to two renders per minute per IP and accepts at most six scenes. Free Render resources are very limited, so longer or concurrent renders may fail or be slow.

## Important limitations

Render's free instance has very limited CPU and memory. It is suitable only for short tests. It cannot practically train or run a modern diffusion video model. The research model under `training/` is separate and is not loaded by this API.
