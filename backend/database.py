import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from backend.rally_engine import LEAD_SEC, MIN_SPEED_PX, MIN_TRAVEL_PX, TAIL_SEC, clip_window, nudge_tuning
from backend.schemas import MISTAKE_OUTCOMES, SLOTS

ROOT = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()


def data_root() -> Path:
    path = Path(os.environ.get("MATCHIQ_DATA", ROOT / "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return Path(os.environ.get("MATCHIQ_DB", data_root() / "matchiq.db"))


@contextmanager
def connect():
    db_path().parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        conn = sqlite3.connect(db_path(), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row(row):
    return dict(row) if row is not None else None


def _columns(conn, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}


def _add_column(conn, table: str, name: str, ddl: str) -> None:
    if table in {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")} and name not in _columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS games (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                duration_sec REAL NOT NULL DEFAULT 0,
                video_path TEXT,
                thumb_path TEXT,
                trimmed_path TEXT,
                rally_count INTEGER NOT NULL DEFAULT 0,
                active_play_sec REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'ready',
                progress REAL NOT NULL DEFAULT 0,
                progress_label TEXT NOT NULL DEFAULT '',
                error TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS players (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
                slot TEXT NOT NULL,
                name TEXT NOT NULL,
                team TEXT NOT NULL DEFAULT 'near',
                is_me INTEGER NOT NULL DEFAULT 0,
                avatar_path TEXT
            );
            CREATE TABLE IF NOT EXISTS rallies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
                rally_index INTEGER NOT NULL,
                serve_start_sec REAL NOT NULL,
                ball_dead_sec REAL NOT NULL,
                duration_sec REAL NOT NULL,
                shot_count INTEGER NOT NULL DEFAULT 1,
                last_player_slot TEXT,
                last_player_id INTEGER,
                last_shot_type TEXT,
                last_outcome TEXT,
                flagged_wrong INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        _add_column(conn, "games", "trimmed_path", "TEXT")
        _add_column(conn, "games", "active_play_sec", "REAL NOT NULL DEFAULT 0")
        _add_column(conn, "players", "team", "TEXT NOT NULL DEFAULT 'near'")
        _add_column(conn, "rallies", "shot_count", "INTEGER NOT NULL DEFAULT 1")
        _add_column(conn, "rallies", "last_player_slot", "TEXT")
        _add_column(conn, "rallies", "last_player_id", "INTEGER")
        _add_column(conn, "rallies", "last_shot_type", "TEXT")
        _add_column(conn, "rallies", "last_outcome", "TEXT")
        _add_column(conn, "rallies", "flagged_wrong", "INTEGER NOT NULL DEFAULT 0")
        defaults = {"my_name": "Me", "pin": "", "pre_pad_sec": str(LEAD_SEC), "post_pad_sec": str(TAIL_SEC)}
        for key, value in defaults.items():
            conn.execute("INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)", (key, value))


def get_setting(key: str, default: str = "") -> str:
    with connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def settings_public() -> dict:
    pin = get_setting("pin", "")
    return {
        "my_name": get_setting("my_name", "Me"),
        "has_pin": bool(pin),
        "pre_pad_sec": LEAD_SEC,
        "post_pad_sec": TAIL_SEC,
    }


def pin_ok(value: str) -> bool:
    stored = get_setting("pin", "")
    if not stored:
        return True
    return value == stored


def team_for_slot(slot: str) -> str:
    return "far" if str(slot).startswith("Far") else "near"


def create_game(title: str, video_path: str | None = None, duration_sec: float = 0, status: str = "ready") -> int:
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO games(title, created_at, duration_sec, video_path, status, progress, progress_label)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (title, _now(), duration_sec, video_path, status, 1 if status == "ready" else 0, "Ready" if status == "ready" else "Queued"),
        )
        return int(cur.lastrowid)


def update_game(game_id: int, **fields) -> None:
    allowed = {
        "title", "duration_sec", "video_path", "thumb_path", "trimmed_path", "rally_count",
        "active_play_sec", "status", "progress", "progress_label", "error",
    }
    sets = [f"{k} = ?" for k in fields if k in allowed]
    vals = [fields[k] for k in fields if k in allowed]
    if not sets:
        return
    vals.append(game_id)
    with connect() as conn:
        conn.execute(f"UPDATE games SET {', '.join(sets)} WHERE id = ?", vals)


def delete_game(game_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM games WHERE id = ?", (game_id,))


def add_player(game_id: int, slot: str, name: str, is_me: bool = False, avatar_path: str | None = None) -> int:
    with connect() as conn:
        if is_me:
            conn.execute("UPDATE players SET is_me = 0 WHERE game_id = ?", (game_id,))
        cur = conn.execute(
            "INSERT INTO players(game_id, slot, name, team, is_me, avatar_path) VALUES (?, ?, ?, ?, ?, ?)",
            (game_id, slot, name, team_for_slot(slot), 1 if is_me else 0, avatar_path),
        )
        return int(cur.lastrowid)


def annotate_players(players: list[dict]) -> list[dict]:
    for player in players:
        player["team"] = player.get("team") or team_for_slot(player.get("slot") or "")
        player["is_me"] = int(player.get("is_me") or 0)
    me = next((p for p in players if p["is_me"]), None)
    for player in players:
        player["is_partner"] = bool(me and player["id"] != me["id"] and player["team"] == me["team"])
    return players


def update_player(player_id: int, name: str | None = None, is_me: bool | None = None) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM players WHERE id = ?", (player_id,)).fetchone()
        if row is None:
            return None
        if is_me:
            conn.execute("UPDATE players SET is_me = 0 WHERE game_id = ?", (row["game_id"],))
        sets, vals = [], []
        if name is not None:
            sets.append("name = ?")
            vals.append(name)
        if is_me is not None:
            sets.append("is_me = ?")
            vals.append(1 if is_me else 0)
        if sets:
            vals.append(player_id)
            conn.execute(f"UPDATE players SET {', '.join(sets)} WHERE id = ?", vals)
        updated = conn.execute("SELECT * FROM players WHERE id = ?", (player_id,)).fetchone()
    players = annotate_players([_row(updated)])
    return players[0]


def add_rally(game_id: int, **fields) -> int:
    with connect() as conn:
        start = float(fields["serve_start_sec"])
        end = float(fields["ball_dead_sec"])
        cur = conn.execute(
            """
            INSERT INTO rallies(
                game_id, rally_index, serve_start_sec, ball_dead_sec, duration_sec,
                shot_count, last_player_slot, last_player_id, last_shot_type, last_outcome, flagged_wrong
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                game_id,
                fields["rally_index"],
                start,
                end,
                max(0.1, end - start),
                int(fields.get("shot_count") or 1),
                fields.get("last_player_slot"),
                fields.get("last_player_id"),
                fields.get("last_shot_type") or "In-play",
                fields.get("last_outcome") or "",
                1 if fields.get("flagged_wrong") else 0,
            ),
        )
        return int(cur.lastrowid)


def clear_rallies(game_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM rallies WHERE game_id = ?", (game_id,))


def refresh_game_totals(game_id: int) -> None:
    with connect() as conn:
        game = conn.execute("SELECT duration_sec FROM games WHERE id = ?", (game_id,)).fetchone()
        duration = game["duration_sec"] if game else 0
        rows = conn.execute(
            "SELECT serve_start_sec, ball_dead_sec FROM rallies WHERE game_id = ?",
            (game_id,),
        ).fetchall()
        active = 0.0
        for row in rows:
            start, end = clip_window(row["serve_start_sec"], row["ball_dead_sec"], duration)
            active += max(0.0, end - start)
        conn.execute(
            "UPDATE games SET rally_count = ?, active_play_sec = ? WHERE id = ?",
            (len(rows), active, game_id),
        )


def _players(conn, game_id: int) -> list[dict]:
    rows = conn.execute("SELECT * FROM players WHERE game_id = ? ORDER BY id", (game_id,)).fetchall()
    return annotate_players([_row(r) for r in rows])


def _rallies(conn, game_id: int) -> list[dict]:
    rows = conn.execute("SELECT * FROM rallies WHERE game_id = ? ORDER BY rally_index, id", (game_id,)).fetchall()
    game = conn.execute("SELECT duration_sec FROM games WHERE id = ?", (game_id,)).fetchone()
    duration = game["duration_sec"] if game else 0
    items = []
    cursor = 0.0
    for row in rows:
        item = _row(row)
        start, end = clip_window(item["serve_start_sec"], item["ball_dead_sec"], duration)
        item["clip_start_sec"] = start
        item["clip_end_sec"] = end
        item["trimmed_start_sec"] = round(cursor, 2)
        item["trimmed_end_sec"] = round(cursor + (end - start), 2)
        item["flagged_wrong"] = int(item.get("flagged_wrong") or 0)
        cursor += end - start
        items.append(item)
    return items


def list_games() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM games ORDER BY id DESC").fetchall()
    items = []
    for row in rows:
        item = _row(row)
        dur = item["duration_sec"] or 0
        item["active_ratio"] = (item.get("active_play_sec") or 0) / dur if dur else 0
        item["has_thumb"] = bool(item.get("thumb_path"))
        items.append(item)
    return items


def get_game(game_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM games WHERE id = ?", (game_id,)).fetchone()
        if row is None:
            return None
        game = _row(row)
        game["players"] = _players(conn, game_id)
        game["rallies"] = _rallies(conn, game_id)
    dur = game["duration_sec"] or 0
    game["active_ratio"] = (game.get("active_play_sec") or 0) / dur if dur else 0
    game["me"] = next((p for p in game["players"] if p["is_me"]), None)
    game["partner"] = next((p for p in game["players"] if p.get("is_partner")), None)
    return game


def update_rally(rally_id: int, **fields) -> dict | None:
    allowed = {
        "serve_start_sec", "ball_dead_sec", "flagged_wrong", "last_outcome",
        "last_shot_type", "last_player_slot", "shot_count",
    }
    with connect() as conn:
        row = conn.execute("SELECT * FROM rallies WHERE id = ?", (rally_id,)).fetchone()
        if row is None:
            return None
        old_start = float(row["serve_start_sec"])
        old_end = float(row["ball_dead_sec"])
        sets, vals = [], []
        for key, value in fields.items():
            if key not in allowed or value is None:
                continue
            if key == "flagged_wrong":
                value = 1 if value else 0
            sets.append(f"{key} = ?")
            vals.append(value)
        if sets:
            vals.append(rally_id)
            conn.execute(f"UPDATE rallies SET {', '.join(sets)} WHERE id = ?", vals)
            serve = fields.get("serve_start_sec", row["serve_start_sec"])
            dead = fields.get("ball_dead_sec", row["ball_dead_sec"])
            conn.execute("UPDATE rallies SET duration_sec = ? WHERE id = ?", (max(0.1, dead - serve), rally_id))
        updated = conn.execute("SELECT * FROM rallies WHERE id = ?", (rally_id,)).fetchone()
        game_id = row["game_id"]
    start_value = fields.get("serve_start_sec")
    end_value = fields.get("ball_dead_sec")
    new_start = old_start if start_value is None else float(start_value)
    new_end = old_end if end_value is None else float(end_value)
    if new_start != old_start or new_end != old_end:
        tuned = nudge_tuning(
            {
                "min_travel_px": get_setting("min_travel_px", str(MIN_TRAVEL_PX)),
                "min_speed_px": get_setting("min_speed_px", str(MIN_SPEED_PX)),
            },
            new_start - old_start,
            new_end - old_end,
        )
        set_setting("min_travel_px", str(tuned["min_travel_px"]))
        set_setting("min_speed_px", str(tuned["min_speed_px"]))
    refresh_game_totals(game_id)
    return _row(updated)


def replace_rallies(game_id: int, rallies: list[dict]) -> None:
    with connect() as conn:
        players = {p["slot"]: p["id"] for p in _players(conn, game_id)}
    clear_rallies(game_id)
    for index, rally in enumerate(rallies, start=1):
        slot = rally.get("last_player_slot")
        add_rally(
            game_id,
            rally_index=index,
            serve_start_sec=rally["serve_start_sec"],
            ball_dead_sec=rally["ball_dead_sec"],
            shot_count=rally.get("shot_count") or 1,
            last_player_slot=slot,
            last_player_id=players.get(slot) if slot else None,
            last_shot_type=rally.get("last_shot_type") or "In-play",
            last_outcome=rally.get("last_outcome") or "",
        )
    refresh_game_totals(game_id)


def export_intervals(game: dict, mode: str) -> list[tuple[float, float]]:
    duration = game["duration_sec"] or 0
    rallies = game["rallies"]
    me = game.get("me")
    partner = game.get("partner")

    def windows(rows):
        return [clip_window(r["serve_start_sec"], r["ball_dead_sec"], duration) for r in rows]

    if mode == "top10":
        chosen = sorted(rallies, key=lambda r: r["duration_sec"] or 0, reverse=True)[:10]
        chosen = sorted(chosen, key=lambda r: r["serve_start_sec"])
        return windows(chosen)
    if mode == "my_mistakes":
        if not me:
            return []
        chosen = [
            r for r in rallies
            if r.get("last_player_id") == me["id"] and (r.get("last_outcome") or "") in MISTAKE_OUTCOMES
        ]
        return windows(chosen)
    if mode == "partner_mistakes":
        if not partner:
            return []
        chosen = [
            r for r in rallies
            if r.get("last_player_id") == partner["id"] and (r.get("last_outcome") or "") in MISTAKE_OUTCOMES
        ]
        return windows(chosen)
    return windows(rallies)


def me_stats() -> dict:
    games = list_games()
    mistakes = 0
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT r.last_outcome FROM rallies r
            JOIN players p ON p.id = r.last_player_id
            WHERE p.is_me = 1
            """
        ).fetchall()
    for row in rows:
        if (row["last_outcome"] or "") in MISTAKE_OUTCOMES:
            mistakes += 1
    return {"games": len([g for g in games if g["status"] == "ready"]), "my_mistakes": mistakes}
