import "dotenv/config";
import express from "express";
import { jsonrepair } from "jsonrepair";
import { spawn } from "node:child_process";
import { mkdtemp, writeFile, readFile, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const app = express();
app.disable("x-powered-by");
app.use(express.json({ limit: "1mb" }));

const PORT = Number(process.env.PORT || 8080);
const OLLAMA_URL = (process.env.OLLAMA_URL || "").replace(/\/$/, "");
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || "qwen2.5:3b";
const SD_API_URL = (process.env.SD_API_URL || "").replace(/\/$/, "");
const CF_ACCOUNT_ID = process.env.CF_ACCOUNT_ID || "";
const CF_API_TOKEN = process.env.CF_API_TOKEN || "";
const CF_TEXT_MODEL = process.env.CF_TEXT_MODEL || "@cf/zai-org/glm-4.7-flash";
const CF_TEXT_FALLBACK_MODEL = process.env.CF_TEXT_FALLBACK_MODEL || "@cf/meta/llama-3.3-70b-instruct-fp8-fast";
const CF_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell";

const GPU_IMAGE_API_URL = process.env.GPU_IMAGE_API_URL || "";
const GPU_API_TOKEN = process.env.GPU_API_TOKEN || "";
const gpuConfigured = Boolean(GPU_IMAGE_API_URL);

async function runGpuImage(prompt, width = 512, height = 512) {
  if (!gpuConfigured) throw new Error("GPU image endpoint is not configured");
  const headers = { "Content-Type": "application/json", "Accept": "application/json, image/*" };
  if (GPU_API_TOKEN) headers.Authorization = `Bearer ${GPU_API_TOKEN}`;
  const response = await fetchWithTimeout(GPU_IMAGE_API_URL, {
    method: "POST", headers, body: JSON.stringify({ prompt, width, height })
  });
  if (!response.ok) throw new Error(`GPU image service returned HTTP ${response.status}: ${(await response.text().catch(() => "")).slice(0, 300)}`);
  const contentType = response.headers.get("content-type") || "";
  if (contentType.startsWith("image/")) {
    const bytes = Buffer.from(await response.arrayBuffer());
    if (!bytes.length) throw new Error("GPU service returned an empty image");
    return `data:${contentType.split(";")[0]};base64,${bytes.toString("base64")}`;
  }
  const data = await response.json().catch(() => ({}));
  const candidate = data.image || data.dataUrl || data.data_url || data.result?.image || data.result?.dataUrl || data.output?.image || data.images?.[0];
  if (typeof candidate !== "string" || !candidate) throw new Error("GPU service response did not contain an image");
  if (candidate.startsWith("data:image/")) return candidate;
  const mime = data.mimeType || data.mime_type || (candidate.startsWith("/9j/") ? "image/jpeg" : candidate.startsWith("UklGR") ? "image/webp" : "image/png");
  return `data:${mime};base64,${candidate}`;
}

const cloudflareConfigured = Boolean(CF_ACCOUNT_ID && CF_API_TOKEN);
const ALLOWED_ORIGIN = process.env.ALLOWED_ORIGIN || "*";
const REQUEST_TIMEOUT_MS = Math.max(10000, Number(process.env.REQUEST_TIMEOUT_MS || 12000));
const renderHits = new Map();

app.use((req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", ALLOWED_ORIGIN);
  res.setHeader("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
  if (req.method === "OPTIONS") return res.sendStatus(204);
  next();
});

app.use(express.static(path.join(__dirname, "public")));

function cleanText(value, max = 500) {
  return typeof value === "string" ? value.replace(/[\u0000-\u001f]/g, " ").trim().slice(0, max) : "";
}

function extractModelText(result) {
  if (typeof result === "string") return result;
  return result?.response || result?.output_text || result?.choices?.[0]?.message?.content
    || result?.choices?.[0]?.text || result?.message?.content || result?.content || "";
}

function parseStoryboardJson(value) {
  const text = String(value || "").replace(/^\uFEFF/, "").replace(/^\s*```(?:json)?\s*/i, "").replace(/\s*```\s*$/, "").trim();
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  const objectText = start >= 0 && end > start ? text.slice(start, end + 1) : text;
  try { return JSON.parse(objectText); } catch (firstError) {
    // Repair common LLM JSON mistakes: missing commas, quotes, brackets and fences.
    try { return JSON.parse(jsonrepair(objectText)); } catch {}
    let repaired = objectText.replace(/,\s*([}\]])/g, "$1");
    repaired = repaired.replace(/}\s*{/g, "},{").replace(/]\s*\[/g, "],[");
    try { return JSON.parse(repaired); } catch { throw firstError; }
  }
}

function imageDataUrl(image) {
  if (typeof image !== "string" || !image) return "";
  if (image.startsWith("data:image/")) return image;
  const mime = image.startsWith("/9j/") ? "image/jpeg"
    : image.startsWith("UklGR") ? "image/webp"
    : "image/png";
  return "data:" + mime + ";base64," + image;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = REQUEST_TIMEOUT_MS) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    if (!response.body) {
      clearTimeout(timeout);
      return response;
    }
    const reader = response.body.getReader();
    const timedBody = new ReadableStream({
      async pull(streamController) {
        try {
          const { done, value } = await reader.read();
          if (done) {
            clearTimeout(timeout);
            streamController.close();
          } else {
            streamController.enqueue(value);
          }
        } catch (error) {
          clearTimeout(timeout);
          streamController.error(error);
        }
      },
      async cancel(reason) {
        clearTimeout(timeout);
        await reader.cancel(reason);
      }
    });
    return new Response(timedBody, {
      status: response.status,
      statusText: response.statusText,
      headers: response.headers
    });
  } catch (error) {
    clearTimeout(timeout);
    throw error;
  }
}

async function runCloudflareAI(model, input) {
  if (!cloudflareConfigured) throw new Error("Cloudflare Workers AI is not configured");
  const url = `https://api.cloudflare.com/client/v4/accounts/${CF_ACCOUNT_ID}/ai/run/${model}`;
  const response = await fetchWithTimeout(url, {
    method: "POST",
    headers: { "Authorization": `Bearer ${CF_API_TOKEN}`, "Content-Type": "application/json" },
    body: JSON.stringify(input)
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok || data.success === false) {
    const message = data.errors?.[0]?.message || `Cloudflare AI returned HTTP ${response.status}`;
    throw new Error(message);
  }
  return data.result ?? data;
}

async function runCloudflareImage(model, prompt, width = 512, height = 512) {
  if (!cloudflareConfigured) throw new Error("Cloudflare Workers AI is not configured");
  const url = `https://api.cloudflare.com/client/v4/accounts/${CF_ACCOUNT_ID}/ai/run/${model}`;
  const response = await fetchWithTimeout(url, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${CF_API_TOKEN}`,
      "Content-Type": "application/json",
      "Accept": "image/png"
    },
    body: JSON.stringify({ prompt, steps: 4 })
  });
  if (!response.ok) {
    const errorBody = await response.text().catch(() => "");
    let message = `Cloudflare image model returned HTTP ${response.status}`;
    try {
      const errorData = JSON.parse(errorBody);
      message = errorData.errors?.[0]?.message || message;
    } catch {}
    throw new Error(message);
  }
  const contentType = response.headers.get("content-type") || "";
  if (contentType.startsWith("image/")) {
    const bytes = Buffer.from(await response.arrayBuffer());
    if (!bytes.length) throw new Error("Cloudflare returned an empty image");
    return { image: bytes.toString("base64"), mimeType: contentType.split(";")[0] };
  }
  const data = await response.json().catch(() => ({}));
  if (data.success === false) {
    throw new Error(data.errors?.[0]?.message || "Cloudflare image generation failed");
  }
  return data.result ?? data;
}

function run(command, args, timeoutMs = 90000) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, { stdio: ["ignore", "ignore", "pipe"] });
    let stderr = "";
    child.stderr.on("data", chunk => { stderr = (stderr + chunk.toString()).slice(-3000); });
    const timer = setTimeout(() => child.kill("SIGKILL"), timeoutMs);
    child.on("error", error => { clearTimeout(timer); reject(error); });
    child.on("close", code => {
      clearTimeout(timer);
      if (code === 0) resolve();
      else reject(new Error(stderr || `${command} exited with code ${code}`));
    });
  });
}

app.get("/", (_req, res) => {
  res.json({
    service: "Mohsen CPU Video Engine",
    status: "online",
    mode: "cpu-motion-renderer",
    note: "This engine renders template-based motion videos; it is not a generative text-to-video model.",
    endpoints: ["/api/health", "/api/storyboard", "/api/generate-image", "/api/convert-video", "/api/render-video"]
  });
});

app.get("/api/health", async (_req, res) => {
  const result = {
    service: "Mohsen CPU Video Engine",
    status: "online",
    videoEngine: "cpu-motion-renderer",
    ffmpeg: "checking",
    textEngine: cloudflareConfigured ? "cloudflare_configured" : (OLLAMA_URL ? "configured_not_checked" : "not_configured"),
    imageEngine: gpuConfigured ? "gpu_configured" : (cloudflareConfigured ? "cloudflare_configured" : (SD_API_URL ? "configured_not_checked" : "not_configured")),
    gpuImageEngine: gpuConfigured ? "configured" : "not_configured",
    models: { text: cloudflareConfigured ? CF_TEXT_MODEL : OLLAMA_MODEL, image: cloudflareConfigured ? CF_IMAGE_MODEL : null }
  };
  try {
    await run("ffmpeg", ["-version"], 5000);
    result.ffmpeg = "available";
  } catch {
    result.ffmpeg = "missing";
  }
  res.json(result);
});

function makeFallbackScenes(topic, style, count) {
  const beats = [
    ["آغاز داستان", "نمای افتتاحیه و معرفی فضای اصلی داستان"],
    ["ورود به ماجرا", "نمای نزدیک از مهم‌ترین شخصیت یا عنصر موضوع"],
    ["کشف و پیشرفت", "نمای گسترده از اتفاقات و جزئیات مهم"],
    ["نقطه اوج", "لحظه‌ای پرقدرت و چشمگیر از داستان"],
    ["پایان‌بندی", "نمای پایانی سینمایی و به‌یادماندنی"]
  ];
  return Array.from({ length: count }, (_, i) => {
    const beat = beats[i % beats.length];
    return {
      title: beat[0],
      description: beat[1] + "؛ موضوع: " + topic,
      image_prompt: `${style}, cinematic photorealistic visual about: ${topic}. Scene: \${beat[1]}. Rich environmental details, coherent visual storytelling, dramatic natural lighting, professional composition, no text, no watermark.`,
      duration: 4
    };
  });
}

app.post("/api/chat", async (req, res) => {
  if (!cloudflareConfigured && !OLLAMA_URL) {
    return res.status(503).json({ error: "موتور گفت‌وگو تنظیم نشده است." });
  }
  const incoming = Array.isArray(req.body?.messages) ? req.body.messages.slice(-12) : [];
  const messages = incoming.map(item => ({
    role: item?.role === "assistant" ? "assistant" : "user",
    content: cleanText(item?.content, 5000)
  })).filter(item => item.content);
  if (!messages.length) return res.status(400).json({ error: "پیام خالی است." });
  const system = "You are a helpful conversational assistant. Always reply in Persian unless the user asks for another language. Be natural, accurate, concise but useful. Do not generate images or claim to have generated images; this endpoint is for text conversation only.";
  try {
    let result;
    if (cloudflareConfigured) {
      try {
        result = await runCloudflareAI(CF_TEXT_MODEL, {
          messages: [{ role: "system", content: system }, ...messages],
          max_tokens: 1200,
          temperature: 0.65
        });
      } catch (primaryError) {
        console.warn("Primary chat model failed; trying fallback:", cleanText(primaryError.message, 240));
        result = await runCloudflareAI(CF_TEXT_FALLBACK_MODEL, {
          messages: [{ role: "system", content: system }, ...messages],
          max_tokens: 1200,
          temperature: 0.65
        });
      }
    } else {
      const prompt = system + "\n\n" + messages.map(m => (m.role === "assistant" ? "Assistant: " : "User: ") + m.content).join("\n") + "\nAssistant:";
      const response = await fetchWithTimeout(`${OLLAMA_URL}/api/generate`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: OLLAMA_MODEL, prompt, stream: false })
      });
      if (!response.ok) return res.status(502).json({ error: "موتور متن پاسخ مناسبی نداد." });
      const data = await response.json();
      result = { response: data.response || "" };
    }
    const reply = extractModelText(result);
    if (!reply) return res.status(502).json({ error: "پاسخ متنی خالی از مدل دریافت شد." });
    return res.json({ reply });
  } catch (error) {
    console.error("Chat generation failed:", cleanText(error.message, 300));
    return res.status(503).json({ error: "پاسخ‌گویی موقتاً در دسترس نیست؛ دوباره تلاش کن." });
  }
});

app.post("/api/storyboard", async (req, res) => {
  if (!cloudflareConfigured && !OLLAMA_URL) return res.status(503).json({ error: "موتور متن تنظیم نشده است.", hint: "توکن Cloudflare Workers AI و شناسه حساب را در متغیرهای محیطی Render تنظیم کنید." });
  const topic = cleanText(req.body?.topic || req.body?.prompt, 1200);
  const count = Math.min(8, Math.max(2, Number(req.body?.count || 6)));
  const style = cleanText(req.body?.style || "cinematic", 120);
  const language = cleanText(req.body?.language || "Persian", 40);
  if (!topic) return res.status(400).json({ error: "موضوع اسلایدشو را وارد کنید." });
  const prompt = `Create a coherent slideshow storyboard. Topic: ${topic}. Style: ${style}. Scenes: ${count}. Language: ${language}. Return only JSON: {"title":"...","scenes":[{"title":"...","description":"...","image_prompt":"...","duration":3}]}`;
  try {
    let raw;
    if (cloudflareConfigured) {
      const modelInput = {
        messages: [
          { role: "system", content: "You create concise, coherent video storyboards. Return valid JSON only, with no markdown." },
          { role: "user", content: prompt }
        ],
        max_tokens: 1800,
        temperature: 0.7
      };
      let result;
      try {
        result = await runCloudflareAI(CF_TEXT_MODEL, modelInput);
      } catch (primaryError) {
        console.error("Primary text model failed; using local storyboard fallback:", primaryError.message);
        const scenes = makeFallbackScenes(topic, style, count);
        return res.json({ success: true, title: topic, scenes, fallback: true, warning: "مدل متن در زمان مقرر پاسخ نداد؛ سناریوی پشتیبان ساخته شد." });
      }
      raw = result.response
        || result.output_text
        || result.choices?.[0]?.message?.content
        || result.choices?.[0]?.text
        || result.message?.content
        || result.content
        || result.scenes && result
        || result.slides && result
        || result;
    } else {
      const response = await fetchWithTimeout(`${OLLAMA_URL}/api/generate`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: OLLAMA_MODEL, prompt, stream: false, format: "json" })
      });
      if (!response.ok) return res.status(502).json({ error: "موتور متن پاسخ مناسبی نداد." });
      const data = await response.json();
      raw = data.response || "";
    }
    let direct = raw && typeof raw === "object" ? raw : null;
    let textOutput = typeof raw === "string" ? raw : JSON.stringify(raw ?? "");
    let storyboard = direct || {};
    if (!Array.isArray(storyboard.scenes) && !Array.isArray(storyboard.slides) && !Array.isArray(storyboard.shots)) {
      try {
        storyboard = parseStoryboardJson(textOutput);
      } catch (parseError) {
        if (!cloudflareConfigured) throw parseError;
        console.warn("Storyboard JSON malformed; requesting one structured repair.");
        const repairResult = await runCloudflareAI(CF_TEXT_MODEL, {
          messages: [
            { role: "system", content: "You are a JSON repair tool. Return valid JSON only. Preserve all scene content. Never add markdown or commentary." },
            { role: "user", content: `Repair this malformed storyboard into valid JSON with exactly this schema: ${JSON.stringify({ title: "...", scenes: [{ title: "...", description: "...", image_prompt: "...", duration: 3 }] })}. Fix commas, quotes, brackets and truncation. Input:\n${textOutput.slice(0, 12000)}` }
          ],
          max_tokens: 1800,
          temperature: 0
        });
        const repairedText = extractModelText(repairResult);
        if (!repairedText) throw parseError;
        textOutput = repairedText;
        storyboard = parseStoryboardJson(repairedText);
      }
    }
    const sourceScenes = storyboard.scenes || storyboard.slides || storyboard.shots || storyboard.storyboard?.scenes || storyboard.data?.scenes;
    if (!Array.isArray(sourceScenes) || !sourceScenes.length) {
      console.warn("Storyboard model returned no scene array; using guaranteed local storyboard fallback.");
      const scenes = makeFallbackScenes(topic, style, count);
      return res.json({ success: true, title: topic, scenes, fallback: true });
    }
    const scenes = sourceScenes.map((scene, index) => ({
      title: cleanText(scene?.title || scene?.name || `صحنه ${index + 1}`, 180),
      description: cleanText(scene?.description || scene?.caption || scene?.visual_description || "", 900),
      image_prompt: cleanText(scene?.image_prompt || scene?.imagePrompt || scene?.prompt || scene?.visual || scene?.description || "", 1800),
      duration: Math.min(20, Math.max(1, Number(scene?.duration) || 3))
    })).filter(scene => scene.image_prompt || scene.description);
    if (!scenes.length) return res.status(502).json({ error: "مدل صحنه‌های قابل استفاده تولید نکرد.", detail: "صحنه‌ها فاقد توضیح و پرامپت تصویر بودند." });
    res.json({ success: true, title: cleanText(storyboard.title || storyboard.name || topic, 180), scenes });
  } catch (error) {
    console.error("Storyboard failed; using guaranteed local fallback:", error.message);
    const scenes = makeFallbackScenes(topic, style, count);
    res.json({ success: true, title: topic, scenes, fallback: true, warning: "متن سناریو با الگوی پشتیبان ساخته شد." });
  }
});

app.post("/api/enhance-prompt", async (req, res) => {
  const original = cleanText(req.body?.prompt, 2000);
  if (!original) return res.status(400).json({ error: "توضیح تصویر خالی است." });
  if (!cloudflareConfigured) return res.status(503).json({ error: "موتور بهبود پرامپت تنظیم نشده است." });
  const system = "You are a precise multilingual text-to-image prompt engineer. Understand the user's request in its original language before translating it into English. The user's meaning is the specification: preserve every requested subject, number of people or objects, age only if stated, clothing, pose, action, location, time, weather, relationships, camera framing, and style. Never replace the requested action with a generic scene. Never invent attractiveness, emotions, props, extra people, animals, architecture, or story events. Do not omit any concrete detail. If the user asks for a sequence, preserve the order and continuity. Add only neutral visual-production details that do not change the scene (natural lighting, coherent composition, realistic textures). Do not force photorealism if another style is requested. Do not add text, captions, logos, or watermarks unless explicitly requested. Write a complete, specific English prompt of 60 to 100 words. Finish the final sentence. Output ONLY the prompt, no explanation, no quotes, no markdown.";
  const input = { messages: [{ role: "system", content: system }, { role: "user", content: "Translate and expand this exact image request without changing its meaning:\\n" + original }], max_tokens: 1100, temperature: 0.1 };
  const isCompletePrompt = value => typeof value === "string" && value.trim().length >= 100 && /[.!?]$/.test(value.trim());
  try {
    let enhanced = "";
    try {
      const result = await runCloudflareAI(CF_TEXT_MODEL, input);
      enhanced = cleanText(extractModelText(result), 3000);
    } catch (primaryError) {
      console.warn("Primary prompt model failed:", cleanText(primaryError.message, 200));
    }
    if (!isCompletePrompt(enhanced)) {
      console.warn("Primary prompt output was incomplete; retrying with fallback model.");
      const fallbackResult = await runCloudflareAI(CF_TEXT_FALLBACK_MODEL, input);
      enhanced = cleanText(extractModelText(fallbackResult), 3000);
    }
    if (!isCompletePrompt(enhanced)) {
      return res.status(502).json({ error: "مدل نتوانست توضیح کامل و قابل‌اعتماد بسازد. لطفاً دوباره تلاش کن." });
    }
    return res.json({ prompt: enhanced, original });
  } catch (error) {
    console.error("Prompt enhancement failed:", cleanText(error.message, 250));
    return res.status(503).json({ error: "ترجمه و فهم دقیق توضیح تصویر موقتاً در دسترس نیست." });
  }
});

app.post("/api/generate-image", async (req, res) => {
  const prompt = cleanText(req.body?.prompt, 2000);
  if (!prompt) return res.status(400).json({ error: "پرامپت تصویر خالی است." });
  try {
    if (gpuConfigured) {
      try {
        const gpuImage = await runGpuImage(prompt, 512, 512);
        return res.json({ success: true, image: gpuImage, model: "external-gpu", execution: "gpu" });
      } catch (gpuError) {
        console.warn("GPU image service failed; falling back to VORTEX:", cleanText(gpuError.message, 300));
      }
    }
    // Render free services may need time to wake; allow VORTEX a longer window.
    let vortexData = {};
    let vortexStatus = 502;
    try {
      const vortexResponse = await fetchWithTimeout("https://vortex-ai-engine.onrender.com/api/image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt })
      }, 55000);
      vortexStatus = vortexResponse.status;
      vortexData = await vortexResponse.json().catch(() => ({}));
      if (vortexResponse.ok && vortexData.success && vortexData.image) {
        return res.json({ success: true, image: vortexData.image, model: vortexData.model || "VORTEX AI / FLUX Schnell" });
      }
      console.warn("VORTEX image engine unavailable; checking configured fallback:", cleanText(vortexData.error || "", 300));
    } catch (vortexError) {
      console.warn("VORTEX image request failed; checking configured fallback:", cleanText(vortexError.message, 300));
    }
    if (cloudflareConfigured) {
      const result = await runCloudflareImage(CF_IMAGE_MODEL, prompt, 512, 512);
      const image = result.image || result.data?.[0];
      if (!image) return res.status(502).json({ error: "مدل تصویر خروجی تصویری برنگرداند." });
      return res.json({ success: true, image: imageDataUrl(image), model: CF_IMAGE_MODEL });
    }
    if (!SD_API_URL) {
      return res.status(vortexStatus || 502).json({
        error: vortexData.error || "موتور تصویر VORTEX در دسترس نیست."
      });
    }
    const response = await fetchWithTimeout(`${SD_API_URL}/sdapi/v1/txt2img`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, width: 512, height: 512, steps: 10, batch_size: 1 })
    });
    if (!response.ok) return res.status(502).json({ error: "موتور تصویر پاسخ مناسبی نداد." });
    const data = await response.json();
    if (!data.images?.[0]) return res.status(502).json({ error: "تصویری برنگشت." });
    return res.json({ success: true, image: imageDataUrl(data.images[0]) });
  } catch (error) {
    console.error("Image generation failed:", error.message);
    res.status(503).json({ error: "ارتباط با موتور تصویر VORTEX ناموفق بود.", detail: cleanText(error.message, 400) });
  }
});

// Converts browser-recorded WebM into a widely compatible H.264 MP4.
app.post("/api/convert-video", express.raw({ type: ["video/webm", "video/mp4"], limit: "100mb" }), async (req, res) => {
  const inputVideo = req.body;
  if (!Buffer.isBuffer(inputVideo) || inputVideo.length < 1000) {
    return res.status(400).json({ error: "فایل ویدیویی معتبر دریافت نشد." });
  }
  const contentType = req.headers["content-type"] || "";
  const extension = contentType.includes("webm") ? "webm" : "mp4";
  const workDir = await mkdtemp(path.join(os.tmpdir(), "mohsen-convert-"));
  try {
    const inputFile = path.join(workDir, "input." + extension);
    const outputFile = path.join(workDir, "output.mp4");
    await writeFile(inputFile, inputVideo);
    await run("ffmpeg", [
      "-y", "-i", inputFile,
      "-map", "0:v:0", "-map", "0:a?",
      "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
      "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
      "-movflags", "+faststart", outputFile
    ], 120000);
    const video = await readFile(outputFile);
    res.setHeader("Content-Type", "video/mp4");
    res.setHeader("Content-Disposition", 'attachment; filename="mohsen-ai-slideshow.mp4"');
    res.setHeader("Content-Length", video.length);
    res.send(video);
  } catch (error) {
    console.error("Video conversion failed:", error.message);
    if (!res.headersSent) res.status(503).json({ error: "تبدیل ویدیو به MP4 ناموفق بود.", detail: cleanText(error.message, 400) });
  } finally {
    await rm(workDir, { recursive: true, force: true }).catch(() => {});
  }
});

// Renders a short, template-based MP4 on CPU. It does not generate AI imagery.
app.post("/api/render-video", async (req, res) => {
  const ip = req.headers["x-forwarded-for"]?.split(",")[0]?.trim() || req.socket.remoteAddress || "unknown";
  const now = Date.now();
  const recent = (renderHits.get(ip) || []).filter(time => now - time < 60000);
  if (recent.length >= 2) return res.status(429).json({ error: "محدودیت موقت رندر: حداکثر ۲ درخواست در دقیقه." });
  recent.push(now);
  renderHits.set(ip, recent);

  const scenes = Array.isArray(req.body?.scenes) ? req.body.scenes.slice(0, 6) : [];
  if (scenes.length < 2) return res.status(400).json({ error: "حداقل دو صحنه لازم است." });
  const normalized = scenes.map((scene, index) => ({
    title: cleanText(scene?.title || `Scene ${index + 1}`, 70),
    description: cleanText(scene?.description || scene?.text || "", 180)
  }));
  const workDir = await mkdtemp(path.join(os.tmpdir(), "mohsen-render-"));
  try {
    const clips = [];
    const font = "/usr/share/fonts/TTF/DejaVuSans.ttf";
    for (let i = 0; i < normalized.length; i++) {
      const scene = normalized[i];
      const titleFile = path.join(workDir, `title-${i}.txt`);
      const descFile = path.join(workDir, `desc-${i}.txt`);
      const clipFile = path.join(workDir, `clip-${i}.mp4`);
      await writeFile(titleFile, scene.title || "Mohsen AI", "utf8");
      await writeFile(descFile, scene.description || " ", "utf8");
      const bg = ["0x17112b", "0x20204a", "0x102c3b", "0x302044", "0x172b38", "0x241a35"][i % 6];
      const vf = `drawtext=fontfile=${font}:textfile=${titleFile}:fontcolor=white:fontsize=30:x=(w-text_w)/2:y=h*0.38,drawtext=fontfile=${font}:textfile=${descFile}:fontcolor=0xd7d3e8:fontsize=18:x=(w-text_w)/2:y=h*0.52`;
      await run("ffmpeg", [
        "-y", "-f", "lavfi", "-i", `color=c=${bg}:s=480x854:r=12:d=3`,
        "-vf", vf, "-an", "-c:v", "libx264", "-preset", "ultrafast",
        "-crf", "30", "-pix_fmt", "yuv420p", "-t", "3", clipFile
      ], 45000);
      clips.push(clipFile);
    }
    const listFile = path.join(workDir, "concat.txt");
    await writeFile(listFile, clips.map(file => `file '${file}'`).join("\n"), "utf8");
    const outputFile = path.join(workDir, "output.mp4");
    await run("ffmpeg", ["-y", "-f", "concat", "-safe", "0", "-i", listFile, "-c", "copy", "-movflags", "+faststart", outputFile], 20000);
    const video = await readFile(outputFile);
    res.setHeader("Content-Type", "video/mp4");
    res.setHeader("Content-Disposition", 'attachment; filename="mohsen-cpu-video.mp4"');
    res.setHeader("Content-Length", video.length);
    res.send(video);
  } catch (error) {
    console.error("Render failed:", error.message);
    if (!res.headersSent) res.status(503).json({ error: "رندر ویدیو ناموفق بود؛ ممکن است منابع CPU یا حافظه کافی نباشد." });
  } finally {
    await rm(workDir, { recursive: true, force: true }).catch(() => {});
  }
});

app.use((error, _req, res, _next) => {
  console.error(error);
  res.status(500).json({ error: "خطای داخلی سرور." });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Mohsen CPU Video Engine listening on port ${PORT}`);
});