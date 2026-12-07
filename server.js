import express from "express";

const app = express();
app.disable("x-powered-by");
app.use(express.json({ limit: "12mb" }));

const PORT = Number(process.env.PORT || 8080);
const OLLAMA_URL = (process.env.OLLAMA_URL || "http://127.0.0.1:11434").replace(/\/$/, "");
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || "qwen2.5:3b";
const SD_API_URL = (process.env.SD_API_URL || "http://127.0.0.1:7860").replace(/\/$/, "");
const ALLOWED_ORIGIN = process.env.ALLOWED_ORIGIN || "*";
const REQUEST_TIMEOUT_MS = Math.max(10000, Number(process.env.REQUEST_TIMEOUT_MS || 180000));

app.use((req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", ALLOWED_ORIGIN);
  res.setHeader("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
  if (req.method === "OPTIONS") return res.sendStatus(204);
  next();
});

async function fetchWithTimeout(url, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timeout);
  }
}

function cleanText(value, max = 5000) {
  return typeof value === "string" ? value.trim().slice(0, max) : "";
}

app.get("/", (_req, res) => {
  res.json({ service: "Mohsen Slideshow AI Server", status: "online", endpoints: ["/api/health", "/api/storyboard", "/api/generate-image"] });
});

app.get("/api/health", async (_req, res) => {
  const result = {
    service: "Mohsen Slideshow AI Server",
    status: "online",
    textEngine: "not_checked",
    imageEngine: "not_checked",
    models: { text: OLLAMA_MODEL }
  };

  try {
    const response = await fetchWithTimeout(`${OLLAMA_URL}/api/tags`, { method: "GET" });
    result.textEngine = response.ok ? "connected" : "unavailable";
  } catch {
    result.textEngine = "not_connected";
  }

  try {
    const response = await fetchWithTimeout(`${SD_API_URL}/sdapi/v1/options`, { method: "GET" });
    result.imageEngine = response.ok ? "connected" : "unavailable";
  } catch {
    result.imageEngine = "not_connected";
  }

  res.json(result);
});

app.post("/api/storyboard", async (req, res) => {
  const topic = cleanText(req.body?.topic || req.body?.prompt, 1200);
  const count = Math.min(20, Math.max(2, Number(req.body?.count || 6)));
  const style = cleanText(req.body?.style || "cinematic", 120);
  const language = cleanText(req.body?.language || "Persian", 40);

  if (!topic) return res.status(400).json({ error: "موضوع اسلایدشو را وارد کنید." });

  const prompt = `Create a coherent slideshow storyboard.
Topic: ${topic}
Visual style: ${style}
Number of scenes: ${count}
Output language: ${language}
Return ONLY valid JSON in this exact shape:
{"title":"...","scenes":[{"title":"...","description":"...","image_prompt":"Detailed visual prompt in English, no text, no logos, no watermark","duration":5}]}
Make every scene visually distinct but keep one consistent art direction. The scenes must form a clear beginning, middle, and ending.`;

  try {
    const response = await fetchWithTimeout(`${OLLAMA_URL}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: OLLAMA_MODEL, prompt, stream: false, format: "json" })
    });
    if (!response.ok) {
      const detail = await response.text();
      return res.status(502).json({ error: "موتور متن پاسخ مناسبی نداد.", detail: detail.slice(0, 700) });
    }

    const data = await response.json();
    let storyboard;
    try {
      storyboard = JSON.parse(data.response || "{}");
    } catch {
      return res.status(502).json({ error: "خروجی مدل JSON معتبر نبود.", raw: cleanText(data.response, 3000) });
    }

    if (!Array.isArray(storyboard.scenes) || storyboard.scenes.length === 0) {
      return res.status(502).json({ error: "مدل صحنه‌ای تولید نکرد." });
    }
    res.json({ success: true, ...storyboard });
  } catch (error) {
    const message = error.name === "AbortError" ? "زمان پاسخ موتور متن تمام شد." : "اتصال به موتور متن برقرار نشد.";
    res.status(503).json({ error: message, hint: "مطمئن شوید Ollama در دسترس است و مدل تنظیم‌شده نصب شده است." });
  }
});

app.post("/api/generate-image", async (req, res) => {
  const prompt = cleanText(req.body?.prompt, 3000);
  if (!prompt) return res.status(400).json({ error: "پرامپت تصویر خالی است." });

  const width = Math.min(1024, Math.max(256, Number(req.body?.width || 768)));
  const height = Math.min(1024, Math.max(256, Number(req.body?.height || 768)));
  const steps = Math.min(40, Math.max(1, Number(req.body?.steps || 20)));

  try {
    const response = await fetchWithTimeout(`${SD_API_URL}/sdapi/v1/txt2img`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        negative_prompt: "text, watermark, logo, blurry, low quality, distorted anatomy",
        width,
        height,
        steps,
        batch_size: 1
      })
    });

    if (!response.ok) {
      const detail = await response.text();
      return res.status(502).json({ error: "موتور تصویر پاسخ مناسبی نداد.", detail: detail.slice(0, 700) });
    }

    const data = await response.json();
    const image = data.images?.[0];
    if (!image) return res.status(502).json({ error: "موتور تصویر فایلی برنگرداند." });
    res.json({ success: true, image: image.startsWith("data:") ? image : `data:image/png;base64,${image}` });
  } catch (error) {
    const message = error.name === "AbortError" ? "زمان تولید تصویر تمام شد." : "اتصال به موتور تصویر برقرار نشد.";
    res.status(503).json({ error: message, hint: "مطمئن شوید Stable Diffusion WebUI با API فعال در دسترس است." });
  }
});

app.use((error, _req, res, _next) => {
  console.error(error);
  res.status(500).json({ error: "خطای داخلی سرور." });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Mohsen Slideshow AI Server listening on port ${PORT}`);
});