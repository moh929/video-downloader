"""Video downloader: FastAPI + yt-dlp + ffmpeg.

One page, one paste, quality list, then the chosen file is streamed back.
No API keys, no accounts, no database. Temp files are deleted after each send.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import socket
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vidapp")

MAX_DURATION_SECONDS = int(os.getenv("MAX_DURATION_MINUTES", "30")) * 60
MAX_FILESIZE_BYTES = int(os.getenv("MAX_FILESIZE_MB", "300")) * 1024 * 1024
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT_DOWNLOADS", "2"))
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW = 600
COOKIES_FILE = os.getenv("YTDLP_COOKIES_FILE", "").strip()
COOKIES_TEXT = os.getenv("YTDLP_COOKIES", "").strip()

BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(tempfile.gettempdir()) / "vidapp"
WORK_DIR.mkdir(parents=True, exist_ok=True)

if COOKIES_TEXT:
    # A host with no persistent disk can take the Netscape cookie file as text.
    _cookie_path = WORK_DIR / "cookies.txt"
    _cookie_path.write_text(COOKIES_TEXT + "\n", encoding="utf-8")
    COOKIES_FILE = str(_cookie_path)

PRESETS = {
    "best": {"label": "أعلى جودة", "height": 100000},
    "1080": {"label": "1080p", "height": 1080},
    "720": {"label": "720p", "height": 720},
    "480": {"label": "480p", "height": 480},
    "360": {"label": "360p", "height": 360},
    "audio": {"label": "صوت فقط", "height": 0},
}

app = FastAPI(title="Video Downloader", docs_url=None, redoc_url=None)
_slots = asyncio.Semaphore(MAX_CONCURRENT)
_hits: dict[str, list[float]] = {}


class BadInput(Exception):
    """The link itself cannot be used."""


class TooMany(Exception):
    """Rate limit hit."""


class InfoRequest(BaseModel):
    url: str


def format_selector(preset: str) -> str:
    if preset == "audio":
        return "bestaudio[ext=m4a]/bestaudio/best"
    height = PRESETS[preset]["height"]
    return (
        f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={height}]+bestaudio/"
        f"best[height<={height}]/best"
    )


def base_opts() -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 20,
        "retries": 2,
        "fragment_retries": 3,
        "nocheckcertificate": True,
        "restrictfilenames": True,
        "no_color": True,
        "noprogress": True,
    }
    if COOKIES_FILE and Path(COOKIES_FILE).is_file():
        opts["cookiefile"] = COOKIES_FILE
    return opts


def _reject_private_host(host: str) -> None:
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except socket.gaierror:
        raise BadInput("مش لاقي الموقع ده. اتأكد من الرابط.")
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise BadInput("الرابط ده مش مسموح.")


def normalize_url(raw: str) -> str:
    if not isinstance(raw, str):
        raise BadInput("الصق رابط الفيديو الأول.")
    url = raw.strip()
    if not url:
        raise BadInput("الصق رابط الفيديو الأول.")
    if len(url) > 2048:
        raise BadInput("الرابط طويل أوي.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise BadInput("الرابط لازم يبدأ بـ http أو https.")
    host = (parsed.hostname or "").strip().lower()
    if not host or "." not in host:
        raise BadInput("الرابط مش مفهوم.")
    if host.endswith(".local") or host.endswith(".internal") or host == "localhost":
        raise BadInput("الرابط ده مش مسموح.")
    _reject_private_host(host)
    return url


def check_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = [t for t in _hits.get(ip, []) if now - t < RATE_LIMIT_WINDOW]
    if len(bucket) >= RATE_LIMIT_REQUESTS:
        raise TooMany()
    bucket.append(now)
    _hits[ip] = bucket


def friendly_error(message: str) -> str:
    text = (message or "").lower()
    if "sign in" in text or "not a bot" in text or "confirm you" in text or "cookies" in text:
        return (
            "الموقع ده طلب تسجيل دخول أو تأكيد إنك مش روبوت. يوتيوب بيعمل كده كتير "
            "مع السيرفرات المجانية. جرّب منصة تانية، أو اقرأ جزء الكوكيز في الدليل."
        )
    if "does not pass filter" in text or "duration" in text:
        return "الفيديو أطول من الحد المسموح على السيرفر ده."
    if "max-filesize" in text or "larger than" in text or "too large" in text:
        return "الفيديو أكبر من الحد المسموح على السيرفر ده."
    if "private" in text:
        return "الفيديو ده خاص أو محتاج تسجيل دخول."
    if "unsupported url" in text or "no suitable" in text:
        return "الرابط ده مش مدعوم. جرّب رابط فيديو مباشر."
    if "not available" in text or "removed" in text or "deleted" in text or "no video" in text:
        return "الفيديو ده مش متاح أو اتشال."
    if "country" in text or "geo" in text or "region" in text:
        return "الفيديو ده مش متاح من مكان السيرفر."
    if "is live" in text or "live event" in text:
        return "البث المباشر مش مدعوم."
    if "timed out" in text or "timeout" in text:
        return "السيرفر اتأخر في الرد. جرّب تاني."
    if "invalid url" in text or "is not a valid" in text:
        return "الرابط مش صح."
    return "مش قادر أحمّل الفيديو ده. جرّب رابط تاني أو منصة تانية."


def _size(fmt: dict | None) -> int | None:
    if not fmt:
        return None
    for key in ("filesize", "filesize_approx"):
        value = fmt.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return None


def _best_video_at(formats: list[dict], max_height: int) -> dict | None:
    candidates = [
        f for f in formats
        if f.get("vcodec") not in (None, "none") and (f.get("height") or 0) <= max_height
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda f: ((f.get("height") or 0), (f.get("tbr") or 0), (f.get("fps") or 0)),
        reverse=True,
    )
    return candidates[0]


def _best_audio(formats: list[dict]) -> dict | None:
    candidates = [
        f for f in formats
        if f.get("acodec") not in (None, "none") and f.get("vcodec") in (None, "none")
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda f: (f.get("abr") or f.get("tbr") or 0), reverse=True)
    return candidates[0]


def build_qualities(info: dict) -> list[dict]:
    formats = info.get("formats") or [info]
    audio = _best_audio(formats)
    audio_size = _size(audio) or 0
    found: list[dict] = []
    seen: set[int] = set()

    for preset_id in ("best", "1080", "720", "480", "360"):
        limit = PRESETS[preset_id]["height"]
        video = _best_video_at(formats, limit)
        if not video:
            continue
        height = int(video.get("height") or 0)
        if height in seen:
            continue
        seen.add(height)
        video_size = _size(video) or 0
        total = video_size + audio_size if video_size else None
        found.append({
            "id": preset_id,
            "label": f"{height}p" if height else PRESETS[preset_id]["label"],
            "ext": "mp4",
            "filesize": total,
        })

    if audio:
        found.append({
            "id": "audio",
            "label": "صوت فقط",
            "ext": "m4a",
            "filesize": _size(audio),
        })
    return found


def _extract(url: str) -> dict:
    opts = base_opts()
    opts["skip_download"] = True
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def _download(url: str, preset: str, target: Path) -> Path:
    opts = base_opts()
    opts.update({
        "format": format_selector(preset),
        "outtmpl": str(target / "%(title).70s.%(ext)s"),
        "merge_output_format": "mp4",
        "max_filesize": MAX_FILESIZE_BYTES,
        "match_filter": yt_dlp.utils.match_filter_func(
            f"duration < {MAX_DURATION_SECONDS}"
        ),
    })
    if preset == "audio":
        opts["postprocessors"] = [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "m4a",
            "preferredquality": "192",
        }]
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    produced = [p for p in target.iterdir() if p.is_file()]
    if not produced:
        raise RuntimeError("no file was produced")
    produced.sort(key=lambda p: p.stat().st_size, reverse=True)
    return produced[0]


def _cleanup(path: Path) -> None:
    try:
        for child in path.iterdir():
            child.unlink(missing_ok=True)
        path.rmdir()
    except OSError:
        pass


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True}


@app.post("/api/info")
async def info(payload: InfoRequest) -> JSONResponse:
    try:
        url = await run_in_threadpool(normalize_url, payload.url)
    except BadInput as exc:
        return _error(400, str(exc))

    try:
        data = await run_in_threadpool(_extract, url)
    except yt_dlp.utils.DownloadError as exc:
        log.warning("info failed: %s", exc)
        return _error(422, friendly_error(str(exc)))
    except Exception as exc:  # noqa: BLE001
        log.exception("info crashed")
        return _error(500, friendly_error(str(exc)))

    duration = data.get("duration") or 0
    if duration and duration > MAX_DURATION_SECONDS:
        return _error(
            422,
            f"الفيديو أطول من {MAX_DURATION_SECONDS // 60} دقيقة، والسيرفر المجاني مش هيعرف يخلّصه.",
        )

    qualities = build_qualities(data)
    if not qualities:
        return _error(422, "مش لاقي جودة تنفع للفيديو ده.")

    return JSONResponse({
        "title": data.get("title") or "فيديو",
        "uploader": data.get("uploader") or data.get("channel") or "",
        "duration": duration,
        "thumbnail": data.get("thumbnail") or "",
        "max_filesize_mb": MAX_FILESIZE_BYTES // (1024 * 1024),
        "max_duration_minutes": MAX_DURATION_SECONDS // 60,
        "qualities": qualities,
    })


@app.get("/api/file")
async def file(url: str, preset: str = "best", request: Request = None) -> FileResponse:
    try:
        check_rate_limit(request)
    except TooMany:
        return _error(429, "استخدمت الموقع كتير. استنى شوية وجرّب تاني.")

    if preset not in PRESETS:
        return _error(400, "اختار جودة من القايمة.")
    try:
        clean = await run_in_threadpool(normalize_url, url)
    except BadInput as exc:
        return _error(400, str(exc))

    try:
        await asyncio.wait_for(_slots.acquire(), timeout=90)
    except asyncio.TimeoutError:
        return _error(503, "الموقع مشغول دلوقتي. جرّب بعد دقيقة.")

    target = WORK_DIR / uuid.uuid4().hex
    target.mkdir(parents=True, exist_ok=True)
    try:
        produced = await run_in_threadpool(_download, clean, preset, target)
    except yt_dlp.utils.DownloadError as exc:
        log.warning("download failed: %s", exc)
        _cleanup(target)
        _slots.release()
        return _error(422, friendly_error(str(exc)))
    except Exception as exc:  # noqa: BLE001
        log.exception("download crashed")
        _cleanup(target)
        _slots.release()
        return _error(500, friendly_error(str(exc)))

    if produced.stat().st_size > MAX_FILESIZE_BYTES:
        _cleanup(target)
        _slots.release()
        return _error(422, "الملف أكبر من الحد المسموح على السيرفر ده.")

    def _release() -> None:
        _cleanup(target)
        _slots.release()

    return FileResponse(
        produced,
        media_type="audio/mp4" if preset == "audio" else "video/mp4",
        filename=produced.name,
        background=BackgroundTask(_release),
    )


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    page = (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(page)

