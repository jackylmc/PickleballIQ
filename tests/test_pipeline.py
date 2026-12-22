import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.cv_media import export_reel, has_audio, is_valid_mp4, trim_clip
from backend.database import (
    add_player,
    add_rally,
    create_game,
    export_intervals,
    get_game,
    init_db,
    refresh_game_totals,
    update_player,
    update_rally,
)
from backend.main import app
from backend.rally_engine import LEAD_SEC, TAIL_SEC, _flights, clip_window, detect_rallies, merge_rallies, nudge_tuning
from backend.schemas import SLOTS


def _probe(path: Path) -> dict:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        stderr=subprocess.DEVNULL,
    )
    return json.loads(raw.decode())


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("MATCHIQ_DB", str(tmp_path / "matchiq.db"))
    monkeypatch.setenv("MATCHIQ_DATA", str(tmp_path / "data"))
    init_db()
    return tmp_path


def _moving_ball_video(path: Path) -> None:
    """8s 30fps clip: quiet, yellow ball flies, quiet, yellow ball flies. Sine audio."""
    work = path.parent / "_frames"
    work.mkdir(exist_ok=True)
    fps = 30
    width, height = 640, 360
    for i in range(fps * 8):
        frame = np.full((height, width, 3), (40, 90, 40), dtype=np.uint8)
        t = i / fps
        if 2.0 <= t <= 3.6:
            u = (t - 2.0) / 1.6
            x, y = int(200 + u * 30), int(80 + u * 200)
            cv2.circle(frame, (x, y), 5, (0, 230, 255), -1)
        elif 5.8 <= t <= 7.2:
            u = (t - 5.8) / 1.4
            x, y = int(250 - u * 20), int(280 - u * 190)
            cv2.circle(frame, (x, y), 5, (0, 230, 255), -1)
        cv2.imwrite(str(work / f"{i:04d}.png"), frame)
    wav = path.parent / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=880:duration=8", str(wav)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "30", "-i", str(work / "%04d.png"), "-i", str(wav),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )


def test_merge_and_pad_rules():
    merged = merge_rallies([(1.0, 2.0), (2.4, 3.1), (8.0, 9.0)])
    assert merged == [(1.0, 3.1), (8.0, 9.0)]
    start, end = clip_window(10.0, 14.0, 20.0)
    assert start == pytest.approx(10.0 - LEAD_SEC)
    assert end == pytest.approx(14.0 + TAIL_SEC)


def test_saved_game_me_partner_mistakes(db):
    game_id = create_game("Sunday", duration_sec=120, status="ready")
    ids = {slot: add_player(game_id, slot, slot) for slot in SLOTS}
    update_player(ids["Near-Right"], name="jacky", is_me=True)
    add_rally(game_id, rally_index=1, serve_start_sec=2, ball_dead_sec=5, shot_count=3, last_player_slot="Near-Right", last_player_id=ids["Near-Right"], last_shot_type="3rd Shot", last_outcome="Into Net")
    add_rally(game_id, rally_index=2, serve_start_sec=12, ball_dead_sec=16, shot_count=4, last_player_slot="Near-Left", last_player_id=ids["Near-Left"], last_shot_type="Dink", last_outcome="Out")
    add_rally(game_id, rally_index=3, serve_start_sec=22, ball_dead_sec=24, shot_count=2, last_player_slot="Far-Left", last_player_id=ids["Far-Left"], last_shot_type="Return", last_outcome="Into Net")
    add_rally(game_id, rally_index=4, serve_start_sec=40, ball_dead_sec=52, shot_count=8, last_player_slot="Near-Right", last_player_id=ids["Near-Right"], last_shot_type="In-play", last_outcome="")
    refresh_game_totals(game_id)
    game = get_game(game_id)
    assert game["rally_count"] == 4
    assert game["me"]["name"] == "jacky"
    assert game["partner"]["slot"] == "Near-Left"
    mine = export_intervals(game, "my_mistakes")
    partner = export_intervals(game, "partner_mistakes")
    top = export_intervals(game, "top10")
    full = export_intervals(game, "full")
    assert len(mine) == 1
    assert len(partner) == 1
    assert len(top) == 4
    assert len(full) == 4
    start, end = mine[0]
    assert start == pytest.approx(2 - LEAD_SEC)
    assert end == pytest.approx(5 + TAIL_SEC)


def test_wrong_cut_feedback(db):
    game_id = create_game("fix", duration_sec=30, status="ready")
    rid = add_rally(game_id, rally_index=1, serve_start_sec=4, ball_dead_sec=8, shot_count=2)
    updated = update_rally(rid, flagged_wrong=True, serve_start_sec=4.5, ball_dead_sec=7.2)
    assert updated["flagged_wrong"] == 1
    assert updated["serve_start_sec"] == 4.5
    game = get_game(game_id)
    start, end = export_intervals(game, "full")[0]
    assert start == pytest.approx(4.5 - LEAD_SEC)
    assert end == pytest.approx(7.2 + TAIL_SEC)


def test_ffmpeg_audio_trim_and_dead_time_removed(db, tmp_path):
    source = tmp_path / "source.mp4"
    _moving_ball_video(source)
    shot = tmp_path / "shot.mp4"
    reel = tmp_path / "reel.mp4"
    trim_clip(source, shot, 2.0, 4.0)
    export_reel(source, [(2.0, 3.8), (5.8, 7.4)], reel)
    for path in (shot, reel):
        assert is_valid_mp4(path)
        info = _probe(path)
        video = next(s for s in info["streams"] if s["codec_type"] == "video")
        audio = next(s for s in info["streams"] if s["codec_type"] == "audio")
        assert video["codec_name"] == "h264"
        assert video["pix_fmt"] == "yuv420p"
        assert audio["codec_name"] == "aac"
        assert has_audio(path)
    duration = float(_probe(reel)["format"]["duration"])
    assert duration == pytest.approx(3.4, abs=0.8)
    assert duration < 6.5


def test_inplace_bounce_is_not_a_serve():
    hits = []
    t = 1.0
    for i in range(16):
        y = 150 if i % 2 == 0 else 176
        hits.append((t, [(220, y)]))
        t += 0.07
    assert _flights(hits) == []


def test_nudge_when_the_cut_started_too_early():
    tuned = nudge_tuning({"min_travel_px": 70, "min_speed_px": 120}, 0.8, -0.6)
    assert tuned["min_travel_px"] == 78
    assert tuned["min_speed_px"] == 132


def test_detect_two_traveling_flights(db, tmp_path):
    source = tmp_path / "balls.mp4"
    _moving_ball_video(source)
    result = detect_rallies(source)
    assert result["duration_sec"] == pytest.approx(8.0, abs=0.3)
    assert len(result["rallies"]) >= 2
    first, second = result["rallies"][0], result["rallies"][1]
    assert first["serve_start_sec"] < 3.2
    assert second["serve_start_sec"] > 5.0
    assert first["ball_dead_sec"] < second["serve_start_sec"]


def test_api_health_range_and_export(db, tmp_path):
    source = tmp_path / "match.mp4"
    _moving_ball_video(source)
    game_id = create_game("API", video_path=str(source), duration_sec=8, status="ready")
    ids = {slot: add_player(game_id, slot, slot) for slot in SLOTS}
    update_player(ids["Near-Left"], name="jacky", is_me=True)
    add_rally(
        game_id, rally_index=1, serve_start_sec=2.0, ball_dead_sec=3.5, shot_count=3,
        last_player_slot="Near-Left", last_player_id=ids["Near-Left"], last_shot_type="3rd Shot", last_outcome="Into Net",
    )
    refresh_game_totals(game_id)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["ok"] is True
        listing = client.get("/api/games")
        assert listing.status_code == 200
        detail = client.get(f"/api/games/{game_id}")
        assert detail.status_code == 200
        assert detail.json()["rally_count"] == 1
        exported = client.post(f"/api/games/{game_id}/export", json={"mode": "full"})
        assert exported.status_code == 200
        body = exported.json()
        assert body["total_exported_sec"] > 0
        video = client.get(body["url"])
        assert video.status_code == 200
        assert len(video.content) > 1000
        partial = client.get(f"/api/games/{game_id}/video?trimmed=0", headers={"Range": "bytes=0-1023"})
        assert partial.status_code == 206
        assert len(partial.content) == 1024
        mine = client.post(f"/api/games/{game_id}/export", json={"mode": "my_mistakes"})
        assert mine.status_code == 200
