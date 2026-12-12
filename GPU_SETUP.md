# External GPU image engine

The slideshow server can optionally call an external GPU image-generation endpoint directly before falling back to the VORTEX image server.

Set these environment variables on the host running this Node.js server:

- `GPU_IMAGE_API_URL`: Full HTTPS URL of the GPU service's image-generation POST endpoint.
- `GPU_API_TOKEN`: Optional bearer token. Keep it secret; never commit it to GitHub.

The endpoint receives JSON:

```json
{ "prompt": "A cinematic mountain landscape", "width": 512, "height": 512 }
```

It may return raw image bytes with an `image/*` content type, or JSON containing:
- `image` (base64 or data URL)
- `dataUrl` / `data_url`
- `result.image`
- `result.dataUrl`
- `output.image`
- `images[0]`

For base64 JSON responses, optionally include `mimeType` or `mime_type`.

The request order is: configured GPU endpoint, VORTEX image endpoint, then the existing configured fallback providers. `GET /api/health` reports whether the GPU endpoint URL is configured. It does not verify that the remote GPU is reachable.

**Important:** This code does not provision a GPU. The URL must point to a separately hosted service that actually runs inference on a GPU.
