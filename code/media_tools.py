"""Multimodal VLM media indexer and live crop / video-window inspector using ffmpeg, Pillow, and Claude Vision."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from config import DATASET_DIR, MEDIA_INDEX_PATH, VLM_LIVE_CACHE_PATH
from db import CampaignDB, format_ms_timestamp
from llm_client import AnthropicClient

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv"}

_CACHE_LOCK = threading.Lock()


def resolve_media_path(media_path: str, dataset_dir: Path = DATASET_DIR) -> Path:
    """Resolve a single ads.media_path relative string to an absolute file path under dataset/."""
    clean = media_path.strip()
    p = dataset_dir / clean
    if p.is_file():
        return p
    p2 = dataset_dir / "media" / clean
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Media file not found for media_path={media_path!r} under {dataset_dir}")


def resolve_media_paths(media_path: str, dataset_dir: Path = DATASET_DIR) -> List[Path]:
    """Resolve single or newline-separated carousel media_path values to absolute file paths."""
    lines = [ln.strip() for ln in (media_path or "").splitlines() if ln.strip()]
    return [resolve_media_path(ln, dataset_dir) for ln in lines]


def _encode_pil_jpeg(img: Image.Image, max_dim: int = 1024, quality: int = 88) -> str:
    """Resize preserving aspect ratio to max_dim and return base64-encoded JPEG string."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _burn_timestamp_badge(img: Image.Image, label: str) -> Image.Image:
    """Draw a high-contrast timestamp badge in the top-left corner of a frame."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(18, out.height // 28))
    except OSError:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 8
    draw.rectangle([10, 10, 10 + tw + pad * 2, 10 + th + pad * 2], fill=(0, 0, 0))
    draw.text((10 + pad, 10 + pad), label, fill=(255, 255, 255), font=font)
    return out


def prepare_image_crops(
    image_path: Path,
    *,
    crop_top_pct: Optional[float] = None,
    crop_bottom_pct: Optional[float] = None,
    crop_box: Optional[Sequence[float]] = None,
    max_dim: int = 1024,
) -> List[Tuple[str, str]]:
    """Return list of (label, base64_jpeg) for full or cropped image inspection."""
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        results: List[Tuple[str, str]] = []

        if crop_top_pct is not None:
            pct = max(1.0, min(100.0, float(crop_top_pct)))
            cut_y = max(1, min(h, int(round(h * pct / 100.0))))
            top_img = im.crop((0, 0, w, cut_y))
            results.append((f"TOP {pct:.1f}% CROP (rows 0..{cut_y} of {h}px)", _encode_pil_jpeg(top_img, max_dim)))
            if cut_y < h:
                removed_img = im.crop((0, cut_y, w, h))
                results.append(
                    (
                        f"REMOVED BOTTOM {100.0 - pct:.1f}% STRIP (rows {cut_y}..{h} of {h}px — NOT visible after crop)",
                        _encode_pil_jpeg(removed_img, max_dim),
                    )
                )
            return results

        if crop_bottom_pct is not None:
            pct = max(1.0, min(100.0, float(crop_bottom_pct)))
            cut_y = max(0, min(h - 1, int(round(h * (100.0 - pct) / 100.0))))
            bot_img = im.crop((0, cut_y, w, h))
            results.append((f"BOTTOM {pct:.1f}% CROP (rows {cut_y}..{h} of {h}px)", _encode_pil_jpeg(bot_img, max_dim)))
            return results

        if crop_box is not None and len(crop_box) == 4:
            l_pct, t_pct, r_pct, b_pct = [max(0.0, min(100.0, float(x))) for x in crop_box]
            box = (
                int(round(w * l_pct / 100.0)),
                int(round(h * t_pct / 100.0)),
                max(1, int(round(w * r_pct / 100.0))),
                max(1, int(round(h * b_pct / 100.0))),
            )
            cropped = im.crop(box)
            results.append((f"BOX CROP ({l_pct:.0f}%,{t_pct:.0f}% to {r_pct:.0f}%,{b_pct:.0f}%)", _encode_pil_jpeg(cropped, max_dim)))
            return results

        results.append((f"FULL IMAGE ({w}x{h}px)", _encode_pil_jpeg(im, max_dim)))
        return results


def probe_video_duration_ms(video_path: Path) -> int:
    """Return video duration in milliseconds using ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return 15000
    try:
        return max(1000, int(round(float(proc.stdout.strip()) * 1000.0)))
    except ValueError:
        return 15000


def extract_video_frames(
    video_path: Path,
    *,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    max_frames: int = 6,
    max_dim: int = 1024,
) -> List[Tuple[str, str]]:
    """Extract evenly spaced keyframes strictly within [start_ms, end_ms] with timestamp overlays."""
    duration_ms = probe_video_duration_ms(video_path)
    lo = max(0, int(start_ms)) if start_ms is not None else 0
    hi = min(duration_ms, int(end_ms)) if end_ms is not None else duration_ms
    if hi <= lo:
        hi = min(duration_ms, lo + 1000)

    # Stay slightly inside endpoints so ffmpeg always decodes a valid frame within the served window
    span = max(1, hi - lo)
    margin = min(150, span // 10)
    eff_lo = lo + margin
    eff_hi = max(eff_lo, hi - margin)

    n = max(1, min(max_frames, 8))
    if n == 1 or eff_hi == eff_lo:
        timestamps = [eff_lo]
    else:
        timestamps = [int(round(eff_lo + i * (eff_hi - eff_lo) / (n - 1))) for i in range(n)]

    frames: List[Tuple[str, str]] = []
    for ts_ms in timestamps:
        sec = ts_ms / 1000.0
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{sec:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            continue
        try:
            with Image.open(io.BytesIO(proc.stdout)) as im:
                ts_label = format_ms_timestamp(ts_ms)
                badged = _burn_timestamp_badge(im, ts_label)
                frames.append((f"FRAME @ {ts_label} ({ts_ms}ms)", _encode_pil_jpeg(badged, max_dim=max_dim)))
        except Exception:
            continue
    return frames


def load_json_cache(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_json_cache(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_media_index(path: Path = MEDIA_INDEX_PATH) -> Dict[str, Any]:
    return load_json_cache(path)


def _build_vision_content(images: Sequence[Tuple[str, str]], prompt_text: str) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    for label, b64 in images:
        blocks.append({"type": "text", "text": label})
        blocks.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
            }
        )
    blocks.append({"type": "text", "text": prompt_text})
    return blocks


INDEX_PROMPT = """Analyze this marketing creative asset with forensic accuracy.
Return ONLY valid JSON (no markdown fences) with these exact keys:
{
  "media_type": "image" or "video",
  "summary": "2-3 sentence factual visual summary",
  "visible_text_ocr": ["exact verbatim on-screen text lines, headers, subtitles, badges, prices, edition labels, addresses, URLs"],
  "objects_and_subjects": ["key products, people, poses/facing directions, quantities (e.g., 1 cup vs 2 cups), settings (solo vs family/group), colors"],
  "framing_and_composition": "camera angle, product visibility, UI/screen elements visible",
  "edge_or_footer_details": "any small text, store address, disclaimer, logo, or badge near the bottom/top edges",
  "silent_legibility": "whether the main message/offer is legible without audio in the opening seconds or still image",
  "timeline_notes": ["for videos: key visual events with MM:SS timestamps; empty list for images"]
}
Be completely literal and exact about text, addresses, quantities, colors, and poses. Never guess text you cannot clearly read."""


async def index_single_media(
    *,
    item: Dict[str, Any],
    dataset_dir: Path,
    llm_client: AnthropicClient,
    vlm_model: str,
) -> Tuple[str, Dict[str, Any]]:
    mp = item["media_path"]
    abs_paths = resolve_media_paths(mp, dataset_dir)
    ext = abs_paths[0].suffix.lower()

    if len(abs_paths) > 1:
        frames = []
        for idx, ap in enumerate(abs_paths[:6], start=1):
            for lbl, b64 in prepare_image_crops(ap, max_dim=896):
                frames.append((f"CAROUSEL {idx}/{len(abs_paths)} ({ap.name}) - {lbl}", b64))
        dur_ms = None
        meta_note = f"Brand: {item['brand']}. Carousel asset ({len(abs_paths)} images): {mp}.\n{INDEX_PROMPT}"
    elif ext in VIDEO_EXTS:
        dur_ms = probe_video_duration_ms(abs_paths[0])
        frames = extract_video_frames(abs_paths[0], start_ms=0, end_ms=dur_ms, max_frames=6, max_dim=896)
        meta_note = f"Brand: {item['brand']}. Asset: {mp}. Video duration: {dur_ms/1000.0:.1f}s.\n{INDEX_PROMPT}"
    else:
        frames = prepare_image_crops(abs_paths[0], max_dim=1024)
        dur_ms = None
        meta_note = f"Brand: {item['brand']}. Asset: {mp}.\n{INDEX_PROMPT}"

    content = _build_vision_content(frames, meta_note)
    resp, usage = await llm_client.create_message(
        model=vlm_model,
        messages=[{"role": "user", "content": content}],
        call_type="vlm_index",
        case_id=f"media:{mp}",
        max_tokens=900,
        temperature=0.0,
        enable_cache=False,
    )
    raw_text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
    # Strip optional code fences if model included them
    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[-1]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3].strip()
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        parsed = {
            "media_type": "video" if ext in VIDEO_EXTS else "image",
            "summary": raw_text,
            "visible_text_ocr": [],
            "objects_and_subjects": [],
            "framing_and_composition": "",
            "edge_or_footer_details": "",
            "silent_legibility": "",
            "timeline_notes": [],
        }
    parsed["media_path"] = mp
    parsed["brand"] = item["brand"]
    parsed["ad_ids"] = item["ad_ids"]
    if dur_ms is not None:
        parsed["duration_ms"] = dur_ms
    parsed["indexed_model"] = usage.model
    return mp, parsed


async def index_all_media(
    db: CampaignDB,
    llm_client: AnthropicClient,
    *,
    index_path: Path = MEDIA_INDEX_PATH,
    concurrency: int = 4,
    force: bool = False,
) -> Dict[str, Any]:
    """Pre-index all unique referenced media files into code/cache/media_index.json (resumable)."""
    existing = {} if force else load_media_index(index_path)
    items = db.list_referenced_media_paths()
    todo = [it for it in items if it["media_path"] not in existing]
    if not todo:
        return existing

    sem = asyncio.Semaphore(concurrency)

    async def _worker(it: Dict[str, Any]) -> None:
        async with sem:
            mp, entry = await index_single_media(
                item=it,
                dataset_dir=db.dataset_dir,
                llm_client=llm_client,
                vlm_model=llm_client.config.vlm_model,
            )
            with _CACHE_LOCK:
                existing[mp] = entry
                save_json_cache(index_path, existing)

    await asyncio.gather(*(_worker(it) for it in todo))
    return existing


async def inspect_creative_media(
    *,
    db: CampaignDB,
    llm_client: Optional[AnthropicClient],
    ad_id: str,
    case_id: str = "live",
    mode: str = "full",
    crop_top_pct: Optional[float] = None,
    crop_bottom_pct: Optional[float] = None,
    crop_box: Optional[Sequence[float]] = None,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    focus_question: str = "",
    live_cache_path: Path = VLM_LIVE_CACHE_PATH,
    media_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Live targeted VLM inspection on an ad's image/crop or video playback window."""
    ad = db.get_ad_by_id(ad_id)
    if not ad:
        return {"error": f"Unknown ad_id: {ad_id}"}
    mp = ad.get("media_path") or ""
    if not mp:
        return {
            "ad_id": ad_id,
            "media_path": "",
            "is_text_only": True,
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "visual_inspection": "Text-only ad with no attached image or video asset.",
        }

    abs_paths = resolve_media_paths(mp, db.dataset_dir)
    abs_path = abs_paths[0]
    ext = abs_path.suffix.lower()

    # Normalize mode
    if crop_top_pct is not None or crop_bottom_pct is not None or crop_box is not None:
        eff_mode = "crop"
    elif start_ms is not None or end_ms is not None:
        eff_mode = "video_window"
    else:
        eff_mode = mode or "full"

    # Build deterministic cache key so retries and counterfactual pairs reuse live VLM calls
    key_payload = json.dumps(
        {
            "media_path": mp,
            "mode": eff_mode,
            "crop_top_pct": crop_top_pct,
            "crop_bottom_pct": crop_bottom_pct,
            "crop_box": list(crop_box) if crop_box else None,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "q": (focus_question or "").strip().lower(),
        },
        sort_keys=True,
    )
    cache_key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]

    with _CACHE_LOCK:
        live_cache = load_json_cache(live_cache_path)
        if cache_key in live_cache:
            cached = dict(live_cache[cache_key])
            cached["ad_id"] = ad_id
            cached["cached"] = True
            return cached

    # If offline (no llm_client) and mode == full with pre-index available, return pre-index
    if llm_client is None:
        if media_index and mp in media_index and eff_mode == "full":
            return {
                "ad_id": ad_id,
                "media_path": mp,
                "mode": eff_mode,
                "cached": True,
                "visual_inspection": media_index[mp],
            }
        return {"error": "No LLM client available for live VLM inspection."}

    if ext in VIDEO_EXTS:
        dur_ms = probe_video_duration_ms(abs_path)
        frames = extract_video_frames(
            abs_path,
            start_ms=start_ms,
            end_ms=end_ms,
            max_frames=6,
            max_dim=1024,
        )
        window_desc = (
            f"Served video window {format_ms_timestamp(start_ms or 0)}–{format_ms_timestamp(end_ms or dur_ms)} "
            f"({start_ms or 0}ms–{end_ms or dur_ms}ms) of full {dur_ms/1000.0:.1f}s video."
        )
    elif len(abs_paths) > 1:
        frames = []
        for idx, ap in enumerate(abs_paths[:6], start=1):
            for lbl, b64 in prepare_image_crops(
                ap,
                crop_top_pct=crop_top_pct,
                crop_bottom_pct=crop_bottom_pct,
                crop_box=crop_box,
                max_dim=896,
            ):
                frames.append((f"CAROUSEL {idx}/{len(abs_paths)} ({ap.name}) - {lbl}", b64))
        window_desc = f"Carousel image inspection ({len(abs_paths)} images, mode={eff_mode})."
    else:
        frames = prepare_image_crops(
            abs_path,
            crop_top_pct=crop_top_pct,
            crop_bottom_pct=crop_bottom_pct,
            crop_box=crop_box,
            max_dim=1024,
        )
        window_desc = f"Image inspection (mode={eff_mode}, crop_top_pct={crop_top_pct}, crop_bottom_pct={crop_bottom_pct})."

    q_text = focus_question.strip() or "Describe all visible text (verbatim OCR), products, people, poses, quantities, UI elements, and any edge/footer details."
    prompt = (
        f"You are performing a forensic visual check for marketing ad {ad_id} ({ad['brand']}, {mp}).\n"
        f"{window_desc}\n"
        f"Ad copy for reference: {ad.get('ad_copy') or '(none)'} | CTA: {ad.get('cta') or '(none)'}\n\n"
        f"FOCUS QUESTION:\n{q_text}\n\n"
        "Answer directly, concretely, and literally based ONLY on what is visibly present in the supplied image(s)/frame(s). "
        "Quote exact visible text, addresses, prices, labels, timestamps (from the top-left badge), and clearly distinguish what IS visible in the crop/window vs what is NOT visible (or was in the removed strip)."
    )

    content = _build_vision_content(frames, prompt)
    resp, usage = await llm_client.create_message(
        model=llm_client.config.vlm_model,
        messages=[{"role": "user", "content": content}],
        call_type="vlm_tool",
        case_id=case_id,
        max_tokens=1000,
        temperature=0.0,
        enable_cache=False,
    )
    answer = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()

    result = {
        "ad_id": ad_id,
        "media_path": mp,
        "mode": eff_mode,
        "window_or_crop": window_desc,
        "frames_inspected": [lbl for lbl, _ in frames],
        "focus_question": q_text,
        "visual_inspection": answer,
        "model": usage.model,
        "cached": False,
    }
    with _CACHE_LOCK:
        live_cache = load_json_cache(live_cache_path)
        live_cache[cache_key] = result
        save_json_cache(live_cache_path, live_cache)
    return result
