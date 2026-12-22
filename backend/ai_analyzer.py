"""Gemini video analysis with chunking, model fallback, and a local CV fallback."""

import json
import shutil
import time
from pathlib import Path

from backend.cv_media import probe, segment_rallies_motion, trim_clip, video_duration
from backend.schemas import MatchAnalysisSchema

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

SYSTEM_PROMPT = """
You are a pickleball match analyst watching ONE court only.
Ignore every neighboring court, spectators, and ball toss-backs or pickups between points.
A rally starts at the exact second the server begins the serve motion or makes paddle contact.
A rally ends at ball_dead_sec: the ball hits the net and drops, bounces twice, or lands out.
Do NOT include walking back, celebrating, or tossing the ball to the server.
Label the four players only as Far-Left, Far-Right, Near-Left, Near-Right.
Near players are closest to the camera. Far players are across the net.
Shot 1 is the Serve, shot 2 is the Return, shot 3 is a 3rd shot (Drop, Drive, Hybrid, or Lob).
Use only the allowed shot_type and outcome labels.
highlight_type is one of Poach, Long Rally, Hands Battle, ATP/Erne, Great Winner, or empty.
mistake_type is one of Into Net, Out Long, Out Wide, Double Bounce, Kitchen Fault, Winner (No Error), Unknown, or empty.
For every shot estimate a 20 ft wide by 44 ft long court:
origin_x_ft and landing_x_ft run 0 (left sideline) to 20 (right sideline). Values below 0 or above 20 mean Out Wide.
origin_y_ft and landing_y_ft run 0 at the far baseline, 22 at the net, and 44 at the near baseline. Values below 0 or above 44 mean Out Long. Into Net landings sit on y=22.
est_speed_mph is a realistic pickleball speed between 15 and 58.
arc_height is low, medium, or high.
Return every rally and every individual shot you can see.
""".strip()


def _telemetry_fields(shot: dict, slot: str, shot_type: str, outcome: str) -> dict:
    left = "Left" in slot
    far = str(slot).startswith("Far")

    def num(key, default):
        try:
            value = shot.get(key)
            return default if value is None or value == "" else float(value)
        except (TypeError, ValueError):
            return default

    origin_x = num("origin_x_ft", 5.0 if left else 15.0)
    origin_y = num("origin_y_ft", 8.0 if far else 36.0)
    if outcome == "Out Wide":
        landing_default_x = -1.5 if left else 21.5
    else:
        landing_default_x = 15.0 if left else 5.0
    if outcome == "Into Net":
        landing_default_y = 22.0
    elif outcome == "Out Long":
        landing_default_y = 46.0 if far else -2.0
    else:
        landing_default_y = 30.0 if far else 14.0
    speed_default = 46.0 if shot_type in ("3rd Shot Drive", "Speed-Up", "Overhead Smash", "Poach") else 24.0
    arc = (shot.get("arc_height") or "").lower()
    if arc not in ("low", "medium", "high"):
        if "Lob" in shot_type:
            arc = "high"
        elif shot_type in ("Dink", "Reset", "3rd Shot Drop"):
            arc = "low"
        else:
            arc = "medium"
    speed = min(58.0, max(15.0, num("est_speed_mph", speed_default)))
    return {
        "origin_x_ft": round(origin_x, 2),
        "origin_y_ft": round(origin_y, 2),
        "landing_x_ft": round(num("landing_x_ft", landing_default_x), 2),
        "landing_y_ft": round(num("landing_y_ft", landing_default_y), 2),
        "est_speed_mph": round(speed, 1),
        "arc_height": arc,
    }


def _empty(needs_key: bool, rallies: list[dict], note: str = "") -> dict:
    return {"needs_api_key": needs_key, "rallies": rallies, "note": note}


def normalize_rallies(raw_rallies: list[dict], offset: float, duration: float) -> list[dict]:
    cleaned = []
    for rally in raw_rallies:
        try:
            start = max(0.0, float(rally.get("serve_start_sec") or 0) + offset)
            end = max(start + 0.4, float(rally.get("ball_dead_sec") or start) + offset)
        except (TypeError, ValueError):
            continue
        if duration and start >= duration:
            continue
        if duration:
            end = min(duration, end)
        shots = []
        for shot in rally.get("shots") or []:
            try:
                contact = float(shot.get("contact_sec") or start) + offset
            except (TypeError, ValueError):
                contact = start
            contact = min(max(start, contact), end)
            clip_start = max(start, contact - 1.2)
            clip_end = min(end + 1.2, contact + 1.5)
            if clip_end <= clip_start:
                clip_end = min(end + 1.2, clip_start + 0.8)
            slot = shot.get("player_slot") or "Near-Left"
            shot_type = shot.get("shot_type") or "Other"
            outcome = shot.get("outcome") or "In Play"
            shots.append({
                "shot_number": int(shot.get("shot_number") or len(shots) + 1),
                "contact_sec": round(contact, 2),
                "clip_start_sec": round(clip_start, 2),
                "clip_end_sec": round(clip_end, 2),
                "player_slot": slot,
                "shot_type": shot_type,
                "outcome": outcome,
                "is_best_shot": bool(shot.get("is_best_shot")),
                **_telemetry_fields(shot, slot, shot_type, outcome),
            })
        if not shots:
            shots.append({
                "shot_number": 1,
                "contact_sec": round(start, 2),
                "clip_start_sec": round(max(0.0, start - 0.8), 2),
                "clip_end_sec": round(min(end, start + 1.5), 2),
                "player_slot": "Near-Left",
                "shot_type": "Serve",
                "outcome": "In Play",
                "is_best_shot": False,
            })
        highlight = (rally.get("highlight_type") or "").strip()
        mistake_slot = (rally.get("mistake_player_slot") or "").strip()
        mistake = (rally.get("mistake_type") or "").strip()
        cleaned.append({
            "rally_index": len(cleaned) + 1,
            "serve_start_sec": round(start, 2),
            "ball_dead_sec": round(end, 2),
            "duration_sec": round(end - start, 2),
            "point_winner_team": rally.get("point_winner_team") or "unknown",
            "score_after_rally": rally.get("score_after_rally") or "",
            "is_game_stop": bool(rally.get("is_game_stop")),
            "highlight_type": highlight,
            "mistake_player_slot": mistake_slot,
            "mistake_type": mistake,
            "shots": shots,
        })
    return cleaned


def merge_chunk_results(parts: list[tuple[float, list[dict]]]) -> list[dict]:
    merged: list[dict] = []
    for _offset, rallies in parts:
        for rally in rallies:
            start = float(rally["serve_start_sec"])
            if any(abs(start - existing["serve_start_sec"]) < 2.5 for existing in merged):
                continue
            merged.append(rally)
    merged.sort(key=lambda item: item["serve_start_sec"])
    for index, rally in enumerate(merged, start=1):
        rally["rally_index"] = index
    return merged


def _parse_response(response) -> list[dict]:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, MatchAnalysisSchema):
        return [rally.model_dump() for rally in parsed.rallies]
    if isinstance(parsed, dict):
        return parsed.get("rallies") or []
    text = getattr(response, "text", None) or ""
    data = json.loads(text)
    return data.get("rallies") or []


def _generate(client, model: str, uploaded, fps: int) -> list[dict]:
    from google.genai import types

    file_uri = getattr(uploaded, "uri", None) or uploaded.uri
    kwargs = {"file_data": types.FileData(file_uri=file_uri, mime_type="video/mp4")}
    try:
        kwargs["video_metadata"] = types.VideoMetadata(fps=fps)
    except Exception:
        pass
    part = types.Part(**kwargs)
    response = client.models.generate_content(
        model=model,
        contents=[part, SYSTEM_PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=MatchAnalysisSchema,
            temperature=0.2,
        ),
    )
    return _parse_response(response)


def _wait_until_active(client, uploaded, timeout_sec: int = 180):
    name = getattr(uploaded, "name", None)
    deadline = time.time() + timeout_sec
    current = uploaded
    while time.time() < deadline:
        state = getattr(getattr(current, "state", None), "name", str(getattr(current, "state", "")))
        if state == "ACTIVE":
            return current
        if state == "FAILED":
            raise RuntimeError("Gemini could not process the video")
        time.sleep(2)
        current = client.files.get(name=name)
    raise TimeoutError("Gemini file processing timed out")


def _model_chain(preferred: str) -> list[str]:
    chain = []
    for name in [preferred, *FALLBACK_MODELS]:
        if name and name not in chain:
            chain.append(name)
    return chain


def _analyze_file(client, path: Path, model: str, fps: int) -> tuple[str, list[dict]]:
    uploaded = client.files.upload(file=str(path))
    uploaded = _wait_until_active(client, uploaded)
    errors = []
    for candidate in _model_chain(model):
        try:
            rallies = _generate(client, candidate, uploaded, fps)
            return candidate, rallies
        except Exception as exc:
            message = str(exc)
            errors.append(f"{candidate}: {message}")
            lowered = message.lower()
            if "404" in message or "not found" in lowered or "unsupported" in lowered or "not_found" in lowered:
                continue
            if "schema" in lowered or "json" in lowered:
                continue
            raise
    raise RuntimeError("No Gemini model accepted this video. " + " | ".join(errors[-3:]))


def _chunk_video(src: Path, work: Path, chunk_sec: int = 240, overlap: int = 15) -> list[tuple[float, Path]]:
    duration = video_duration(src)
    if duration <= 300:
        return [(0.0, src)]
    pieces = []
    start = 0.0
    index = 0
    while start < duration - 1:
        dest = work / f"chunk_{index:02d}.mp4"
        trim_clip(src, dest, start, min(duration, start + chunk_sec))
        pieces.append((start, dest))
        if start + chunk_sec >= duration:
            break
        start += chunk_sec - overlap
        index += 1
    return pieces


def analyze_video(video_path: str | Path, api_key: str, model: str, on_progress=None) -> dict:
    path = Path(video_path)
    duration = video_duration(path)
    fps = 3 if duration and duration < 120 else 2

    def report(pct: float, label: str) -> None:
        if on_progress:
            on_progress(pct, label)

    if not api_key:
        report(0.7, "Local court scan (add a Gemini API key for shot-level accuracy)")
        rallies = normalize_rallies(segment_rallies_motion(path), 0, duration)
        return _empty(True, rallies, "Add a Gemini API key in Me → Settings for full shot and winner accuracy.")

    try:
        from google import genai
    except Exception as exc:
        report(0.7, "Gemini SDK unavailable, using local scan")
        rallies = normalize_rallies(segment_rallies_motion(path), 0, duration)
        return _empty(True, rallies, f"Gemini SDK unavailable ({exc}).")

    client = genai.Client(api_key=api_key)
    work = path.parent / "_chunks"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        pieces = _chunk_video(path, work)
        merged_parts = []
        used_model = model
        for index, (offset, piece) in enumerate(pieces):
            report(0.25 + 0.6 * (index / max(1, len(pieces))), f"Gemini is watching part {index + 1} of {len(pieces)}")
            used_model, raw = _analyze_file(client, piece, model, fps)
            merged_parts.append((offset, normalize_rallies(raw, offset, duration)))
        rallies = merge_chunk_results(merged_parts)
        report(0.92, "Saving rallies and shots")
        return {"needs_api_key": False, "rallies": rallies, "note": f"Analyzed with {used_model}", "model": used_model}
    except Exception as exc:
        report(0.7, "Gemini failed, using local scan")
        rallies = normalize_rallies(segment_rallies_motion(path), 0, duration)
        return _empty(True, rallies, f"Gemini analysis failed ({exc}). Showing a local rally scan instead.")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def probe_ok(path: Path) -> bool:
    try:
        probe(path)
        return True
    except Exception:
        return False
