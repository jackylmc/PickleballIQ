import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)

from backend import cv_media, database
from backend.database import (
    add_player,
    create_game,
    delete_game,
    export_intervals,
    get_game,
    get_setting,
    init_db,
    list_games,
    me_stats,
    pin_ok,
    replace_rallies,
    set_setting,
    settings_public,
    update_game,
    update_player,
    update_rally,
)
from backend.rally_engine import MIN_SPEED_PX, MIN_TRAVEL_PX, detect_rallies, last_hitter_slot, tracker_tuning
from backend.schemas import ExportRequest, GamePatch, PlayerPatch, RallyPatch, SettingsPatch, UnlockBody, SLOTS

DIST = ROOT / "frontend" / "dist"
COOKIE = "matchiq_pin"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="MatchIQ", version="2.0.0", lifespan=lifespan)


class PinMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        stored = get_setting("pin", "")
        if not stored:
            return await call_next(request)
        public = (
            path in {"/api/health", "/api/unlock", "/manifest.webmanifest"}
            or path.startswith("/assets/")
            or not path.startswith("/api/")
            or (path == "/api/settings" and request.method == "GET")
        )
        if public:
            return await call_next(request)
        token = request.cookies.get(COOKIE, "") or request.headers.get("x-matchiq-pin", "")
        if token != stored:
            return JSONResponse({"detail": "locked", "needs_pin": True}, status_code=401)
        return await call_next(request)


app.add_middleware(PinMiddleware)


def _game_or_404(game_id: int) -> dict:
    game = get_game(game_id)
    if not game:
        raise HTTPException(404, "Game not found")
    return game


def ranged_file(path: Path, request: Request, media_type: str):
    if not path.exists():
        raise HTTPException(404, "File missing")
    size = path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path, media_type=media_type)
    spec = range_header.replace("bytes=", "").strip()
    if "," in spec:
        raise HTTPException(416, "Only byte ranges are supported")
    start_s, _, end_s = spec.partition("-")
    try:
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else size - 1
    except ValueError as exc:
        raise HTTPException(416, "Bad range") from exc
    end = min(end, size - 1)
    if start < 0 or start > end or start >= size:
        raise HTTPException(416, "Range not satisfiable")
    length = end - start + 1
    with path.open("rb") as handle:
        handle.seek(start)
        data = handle.read(length)
    return Response(
        content=data,
        status_code=206,
        media_type=media_type,
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{size}",
            "Content-Length": str(len(data)),
        },
    )


def _tracker_tuning() -> dict:
    return tracker_tuning({
        "min_travel_px": get_setting("min_travel_px", str(MIN_TRAVEL_PX)),
        "min_speed_px": get_setting("min_speed_px", str(MIN_SPEED_PX)),
    })


def _rebuild_trim(game_id: int) -> None:
    game = get_game(game_id)
    if not game or not game.get("video_path") or not Path(game["video_path"]).exists():
        return
    intervals = export_intervals(game, "full")
    trimmed = database.data_root() / "games" / str(game_id) / "trimmed.mp4"
    if not intervals:
        return
    cv_media.export_reel(game["video_path"], intervals, trimmed)
    update_game(game_id, trimmed_path=str(trimmed))


def _run_analysis(game_id: int, source: Path) -> None:
    game_dir = database.data_root() / "games" / str(game_id)
    game_dir.mkdir(parents=True, exist_ok=True)
    try:
        update_game(game_id, status="processing", progress=0.04, progress_label="Making an iPhone-safe video", error="")
        video = game_dir / "video.mp4"
        if source.resolve() != video.resolve():
            cv_media.normalize_video(source, video)
        duration = cv_media.video_duration(video)
        thumb = game_dir / "thumb.jpg"
        try:
            cv_media.make_thumbnail(video, thumb, min(1.0, duration / 2 if duration else 0.8))
            update_game(game_id, video_path=str(video), thumb_path=str(thumb), duration_sec=duration)
        except Exception:
            update_game(game_id, video_path=str(video), duration_sec=duration)

        existing = get_game(game_id)
        if not existing["players"]:
            update_game(game_id, progress=0.12, progress_label="Finding the four players")
            for person in cv_media.crop_player_avatars(video, game_dir / "avatars"):
                add_player(game_id, person["slot"], person["name"], avatar_path=person["avatar_path"])

        def on_progress(pct: float, label: str) -> None:
            update_game(game_id, progress=0.15 + 0.70 * max(0.0, min(1.0, pct)), progress_label=label)

        result = detect_rallies(video, on_progress=on_progress, tuning=_tracker_tuning())
        rallies = result["rallies"]
        update_game(game_id, progress=0.88, progress_label="Who ended each rally")
        labeled = []
        for rally in rallies:
            try:
                slot = last_hitter_slot(video, rally["ball_dead_sec"], rally.get("last_xy"))
            except Exception:
                slot = "Near-Left"
            labeled.append({**rally, "last_player_slot": slot})
        replace_rallies(game_id, labeled)

        game = get_game(game_id)
        update_game(game_id, duration_sec=result["duration_sec"] or duration, progress=0.93, progress_label="Cutting dead time…")
        intervals = export_intervals(game, "full")
        trimmed = game_dir / "trimmed.mp4"
        if intervals:
            cv_media.export_reel(video, intervals, trimmed)
            update_game(game_id, trimmed_path=str(trimmed))
        update_game(game_id, status="ready", progress=1, progress_label=f"{len(labeled)} rallies")
    except Exception as exc:
        update_game(game_id, status="error", progress=1, progress_label="Failed", error=str(exc))


@app.get("/api/health")
def health():
    return {"ok": True, "service": "matchiq"}


@app.post("/api/unlock")
def unlock(body: UnlockBody):
    if not pin_ok(body.pin):
        raise HTTPException(401, "Wrong PIN")
    response = JSONResponse({"ok": True})
    response.set_cookie(COOKIE, body.pin, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 30)
    return response


@app.get("/api/settings")
def read_settings():
    return settings_public()


@app.put("/api/settings")
def write_settings(body: SettingsPatch, request: Request):
    stored = get_setting("pin", "")
    if stored and request.cookies.get(COOKIE) != stored and body.pin is None:
        raise HTTPException(401, "locked")
    if body.my_name is not None:
        set_setting("my_name", body.my_name.strip() or "Me")
    if body.pin is not None:
        set_setting("pin", body.pin.strip())
    return settings_public()


@app.get("/api/stats")
def read_me_stats():
    return me_stats()


@app.get("/api/games")
def read_games():
    return [
        {
            "id": g["id"],
            "title": g["title"],
            "created_at": g["created_at"],
            "duration_sec": g["duration_sec"],
            "rally_count": g["rally_count"],
            "active_play_sec": g.get("active_play_sec") or 0,
            "active_ratio": g.get("active_ratio") or 0,
            "status": g["status"],
            "progress": g["progress"],
            "progress_label": g["progress_label"],
            "error": g["error"],
            "has_thumb": bool(g.get("thumb_path")),
        }
        for g in list_games()
    ]


@app.post("/api/games/upload")
async def upload_game(file: UploadFile = File(...), title: str = Form("")):
    suffix = Path(file.filename or "match.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v", ".webm"}:
        raise HTTPException(400, "Upload an mp4 or mov video")
    name = (title or Path(file.filename or "Match").stem).strip() or "Match"
    game_id = create_game(name, status="processing")
    folder = database.data_root() / "games" / str(game_id) / "source"
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / f"upload{suffix}"
    with source.open("wb") as handle:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    update_game(game_id, video_path=str(source), progress=0.02, progress_label="Upload received")
    threading.Thread(target=_run_analysis, args=(game_id, source), daemon=True).start()
    return {"id": game_id, "status": "processing"}


@app.post("/api/games/import-local")
def import_local():
    """One-click proof on the PC's match.mp4."""
    source = ROOT / "match.mp4"
    if not source.exists():
        raise HTTPException(404, "match.mp4 is not in the project folder")
    game_id = create_game("match.mp4 proof", video_path=str(source), status="processing")
    threading.Thread(target=_run_analysis, args=(game_id, source), daemon=True).start()
    return {"id": game_id, "status": "processing"}


@app.get("/api/games/{game_id}")
def read_game(game_id: int):
    return _game_or_404(game_id)


@app.get("/api/games/{game_id}/progress")
def read_progress(game_id: int):
    game = _game_or_404(game_id)
    return {
        "id": game_id,
        "status": game["status"],
        "progress": game["progress"],
        "progress_label": game["progress_label"],
        "error": game["error"],
        "rally_count": game.get("rally_count") or 0,
    }


@app.patch("/api/games/{game_id}")
def patch_game(game_id: int, body: GamePatch):
    _game_or_404(game_id)
    if body.title and body.title.strip():
        update_game(game_id, title=body.title.strip())
    return get_game(game_id)


@app.delete("/api/games/{game_id}")
def remove_game(game_id: int):
    _game_or_404(game_id)
    delete_game(game_id)
    folder = database.data_root() / "games" / str(game_id)
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    return {"ok": True}


@app.patch("/api/players/{player_id}")
def patch_player(player_id: int, body: PlayerPatch):
    updated = update_player(player_id, name=body.name, is_me=body.is_me)
    if not updated:
        raise HTTPException(404, "Player not found")
    if body.is_me and body.name is None:
        my_name = get_setting("my_name", "")
        if my_name:
            updated = update_player(player_id, name=my_name, is_me=True) or updated
    return updated


@app.get("/api/players/{player_id}/avatar")
def player_avatar(player_id: int):
    from backend.database import connect
    with connect() as conn:
        row = conn.execute("SELECT avatar_path FROM players WHERE id = ?", (player_id,)).fetchone()
    if not row or not row["avatar_path"] or not Path(row["avatar_path"]).exists():
        raise HTTPException(404, "No avatar")
    return FileResponse(row["avatar_path"], media_type="image/jpeg")


@app.patch("/api/rallies/{rally_id}")
def patch_rally(rally_id: int, body: RallyPatch):
    updated = update_rally(rally_id, **body.model_dump(exclude_none=True))
    if not updated:
        raise HTTPException(404, "Rally not found")
    threading.Thread(target=_rebuild_trim, args=(updated["game_id"],), daemon=True).start()
    return updated


@app.post("/api/games/{game_id}/export")
def export_game(game_id: int, body: ExportRequest):
    game = _game_or_404(game_id)
    if not game.get("video_path") or not Path(game["video_path"]).exists():
        raise HTTPException(400, "Video file is missing")
    intervals = export_intervals(game, body.mode)
    if not intervals:
        raise HTTPException(400, "Nothing to export for that option")
    out_dir = database.data_root() / "games" / str(game_id) / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{body.mode}.mp4"
    cv_media.export_reel(game["video_path"], intervals, dest)
    live = sum(end - start for start, end in intervals)
    full = float(game["duration_sec"] or 0)
    return {
        "url": f"/api/games/{game_id}/exports/{dest.name}",
        "filename": dest.name,
        "total_exported_sec": round(live, 2),
        "dead_time_removed_sec": round(max(0.0, full - live), 2),
        "rally_count": len(intervals),
    }


@app.get("/api/games/{game_id}/exports/{filename}")
def download_export(game_id: int, filename: str, request: Request):
    path = database.data_root() / "games" / str(game_id) / "exports" / Path(filename).name
    return ranged_file(path, request, "video/mp4")


@app.get("/api/games/{game_id}/video")
def stream_video(game_id: int, request: Request, trimmed: int = 1):
    game = _game_or_404(game_id)
    path = Path(game.get("trimmed_path") or "") if trimmed else Path(game.get("video_path") or "")
    if trimmed and (not path.exists()):
        path = Path(game.get("video_path") or "")
    return ranged_file(path, request, "video/mp4")


@app.get("/api/games/{game_id}/thumb")
def game_thumb(game_id: int):
    game = _game_or_404(game_id)
    if not game.get("thumb_path") or not Path(game["thumb_path"]).exists():
        raise HTTPException(404, "No thumbnail")
    return FileResponse(game["thumb_path"], media_type="image/jpeg")


if DIST.exists():
    assets = DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")


@app.get("/manifest.webmanifest")
def manifest():
    return JSONResponse(
        {
            "name": "MatchIQ",
            "short_name": "MatchIQ",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#F4F6F8",
            "theme_color": "#16A34A",
            "icons": [{"src": "/favicon.svg", "sizes": "any", "type": "image/svg+xml"}],
        },
        media_type="application/manifest+json",
    )


@app.get("/{full_path:path}")
def spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(404, "Not found")
    if full_path:
        candidate = DIST / full_path
        if candidate.is_file():
            return FileResponse(candidate)
    index = DIST / "index.html"
    if index.exists():
        return FileResponse(index)
    return HTMLResponse("<h1>MatchIQ</h1><p>Build the phone UI with npm run build in frontend/.</p>", status_code=503)
