"""Safari-safe H.264 transcode, avatar crops, and audio-on rally exports."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SLOTS = ["Far-Left", "Far-Right", "Near-Left", "Near-Right"]


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)


def probe(path: str | Path) -> dict:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        stderr=subprocess.DEVNULL,
    )
    return json.loads(raw.decode("utf-8", errors="replace"))


def video_duration(path: str | Path) -> float:
    try:
        return float(probe(path)["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        return 0.0


def is_valid_mp4(path: str | Path) -> bool:
    file_path = Path(path)
    if not file_path.exists() or file_path.stat().st_size < 800:
        return False
    return any(stream.get("codec_type") == "video" for stream in probe(file_path).get("streams") or [])


def has_audio(path: str | Path) -> bool:
    return any(stream.get("codec_type") == "audio" for stream in probe(path).get("streams") or [])


def _video_stream(info: dict) -> dict:
    for stream in info.get("streams") or []:
        if stream.get("codec_type") == "video":
            return stream
    return {}


def _ios_args() -> list[str]:
    return [
        "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
        "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
        "-movflags", "+faststart",
    ]


def normalize_video(src: str | Path, dst: str | Path) -> Path:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    info = probe(src)
    stream = _video_stream(info)
    codec = stream.get("codec_name")
    pix = stream.get("pix_fmt")
    fmt = (info.get("format") or {}).get("format_name", "")
    already = codec == "h264" and pix == "yuv420p" and "mp4" in fmt and src.suffix.lower() == ".mp4"
    audio_map = ["-map", "0:v:0"]
    if has_audio(src):
        audio_map += ["-map", "0:a:0?"]
    if already and src.resolve() != dst.resolve():
        _run(["ffmpeg", "-y", "-i", str(src), "-c", "copy", "-movflags", "+faststart", str(dst)])
    else:
        cmd = ["ffmpeg", "-y", "-i", str(src), *audio_map, *_ios_args()]
        if not has_audio(src):
            cmd = [
                "ffmpeg", "-y", "-i", str(src),
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-shortest", "-map", "0:v:0", "-map", "1:a:0", *_ios_args(),
            ]
        _run([*cmd, str(dst)])
    return dst


def make_thumbnail(src: str | Path, dst: str | Path, at_sec: float = 0.8) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run(["ffmpeg", "-y", "-ss", f"{max(0.0, at_sec):.2f}", "-i", str(src), "-frames:v", "1", "-q:v", "3", str(dst)])
    return dst


def trim_clip(src: str | Path, dst: str | Path, start: float, end: float) -> Path:
    """Frame-accurate cut with original audio. Never uses -c copy (that replayed 2-3s)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    start = max(0.0, float(start))
    duration = max(0.40, float(end) - start)
    if has_audio(src):
        _run([
            "ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", str(src),
            "-t", f"{duration:.3f}", *_ios_args(), str(dst),
        ])
    else:
        _run([
            "ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", str(src),
            "-f", "lavfi", "-t", f"{duration:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-t", f"{duration:.3f}", "-map", "0:v:0", "-map", "1:a:0", "-shortest",
            *_ios_args(), str(dst),
        ])
    return dst


def export_reel(src: str | Path, intervals: list[tuple[float, float]], dst: str | Path) -> Path:
    """Stitch rallies only. Dead time between intervals is never included. Audio stays on."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not intervals:
        raise ValueError("No intervals to export")
    work = dst.parent / f"_reel_{dst.stem}"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    for index, (start, end) in enumerate(intervals):
        part = work / f"part_{index:03d}.mp4"
        trim_clip(src, part, start, end)
        parts.append(part)
    listing = work / "list.txt"
    with listing.open("w", encoding="utf-8") as handle:
        for part in parts:
            handle.write(f"file '{part.resolve().as_posix()}'\n")
    _run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
        *_ios_args(), str(dst),
    ])
    shutil.rmtree(work, ignore_errors=True)
    return dst


def _placeholder_avatar(path: Path, slot: str) -> None:
    canvas = np.full((240, 240, 3), (34, 197, 94), dtype=np.uint8)
    cv2.putText(canvas, slot.split("-")[0][:1], (78, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
    cv2.imwrite(str(path), canvas)


def crop_player_avatars(video_path: str | Path, out_dir: str | Path) -> list[dict]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * 0.8))
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    people = []
    if ok:
        try:
            from ultralytics import YOLO
            model_path = ROOT / "yolo11n.pt"
            model = YOLO(str(model_path if model_path.exists() else "yolo11n.pt"))
            result = model(frame, classes=[0], conf=0.3, imgsz=320, verbose=False)[0]
            height, width = frame.shape[:2]
            for box in result.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = [float(v) for v in box]
                area = (x2 - x1) * (y2 - y1)
                cx = (x1 + x2) / 2
                if cx < width * 0.02 or cx > width * 0.98:
                    continue
                if area < (width * height) * 0.004:
                    continue
                people.append((area, x1, y1, x2, y2))
        except Exception:
            people = []
    people.sort(reverse=True)
    chosen = people[:4]
    if len(chosen) >= 2 and ok:
        chosen.sort(key=lambda item: (item[2] + item[4]) / 2)
        midpoint = max(1, len(chosen) // 2)
        far = sorted(chosen[:midpoint], key=lambda item: item[1])
        near = sorted(chosen[midpoint:], key=lambda item: item[1])
        while len(far) < 2:
            far.append(far[-1] if far else chosen[0])
        while len(near) < 2:
            near.append(near[-1] if near else chosen[-1])
        ordered = [far[0], far[-1], near[0], near[-1]]
    else:
        ordered = [None, None, None, None]
    height, width = frame.shape[:2] if ok else (720, 1280)
    avatars = []
    for slot, person in zip(SLOTS, ordered):
        dest = out / f"{slot.replace('-', '_').lower()}.jpg"
        if person is None or not ok:
            _placeholder_avatar(dest, slot)
            avatars.append({"slot": slot, "name": slot, "avatar_path": str(dest), "bbox": None})
            continue
        _, x1, y1, x2, y2 = person
        pad_y = (y2 - y1) * 0.08
        y1 = max(0, y1 - pad_y)
        x1, y1, x2, y2 = [int(v) for v in (x1, y1, min(width - 1, x2), min(height - 1, y2))]
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            _placeholder_avatar(dest, slot)
        else:
            side = max(crop.shape[0], crop.shape[1])
            square = np.full((side, side, 3), 244, dtype=np.uint8)
            oy = (side - crop.shape[0]) // 2
            ox = (side - crop.shape[1]) // 2
            square[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
            square = cv2.resize(square, (240, 240))
            cv2.imwrite(str(dest), square)
        avatars.append({"slot": slot, "name": slot, "avatar_path": str(dest), "bbox": (x1, y1, x2 - x1, y2 - y1)})
    return avatars
