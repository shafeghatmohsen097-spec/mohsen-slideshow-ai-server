#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if ! command -v node >/dev/null 2>&1; then
  echo "Node.js 20+ is required: https://nodejs.org/"
  exit 1
fi
if [ ! -d node_modules ]; then npm install; fi
if [ ! -f .env ] && [ -f .env.example ]; then cp .env.example .env; fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Warning: FFmpeg is missing. Install FFmpeg to render MP4 videos."
fi
echo "Open http://localhost:8080 in your browser."
npm start
