"""Traveling-ball rally detector. No court lines are drawn. No Gemini required."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

LEAD_SEC = 0.5
TAIL_SEC = 1.0
MERGE_GAP_SEC = 0.90
MIN_FLIGHT_SPAN = 0.40
MAX_FLIGHT_SPAN = 5.5
MIN_TRAVEL_PX = 70
MIN_PATH_PX = 90
MIN_SPEED_PX = 120
MIN_SAMPLES = 4
MAX_PATH_TRAVEL = 4.2
MAX_REVERSALS_PER_SEC = 2.4
MAX_RALLY_SEC = 16.0

# Outdoor yellow + indoor orange. Sat/val stay high so jerseys drop out.
_YELLOW = ((20, 110, 150), (42, 255, 255))
_ORANGE = ((5, 110, 140), (18, 255, 255))
_LIME = ((42, 90, 140), (52, 255, 255))


def tracker_tuning(raw: dict | None = None) -> dict:
    raw = raw or {}
    return {
        "min_travel_px": float(raw.get("min_travel_px", MIN_TRAVEL_PX)),
        "min_speed_px": float(raw.get("min_speed_px", MIN_SPEED_PX)),
    }


def nudge_tuning(current: dict | None, start_delta: float, end_delta: float) -> dict:
    """A later start means we began too early (bounce or walking). A later end means we cut the point short."""
    tune = tracker_tuning(current)
    travel = tune["min_travel_px"]
    speed = tune["min_speed_px"]
    if start_delta > 0.25:
        travel = min(180.0, travel + 8.0)
    elif start_delta < -0.25:
        travel = max(48.0, travel - 8.0)
    if end_delta > 0.35:
        speed = max(90.0, speed - 12.0)
    elif end_delta < -0.35:
        speed = min(260.0, speed + 12.0)
    return {"min_travel_px": round(travel, 1), "min_speed_px": round(speed, 1)}


def clip_window(serve_start: float, ball_dead: float, duration: float) -> tuple[float, float]:
    start = max(0.0, float(serve_start) - LEAD_SEC)
    end = min(float(duration) if duration else float(ball_dead) + TAIL_SEC, float(ball_dead) + TAIL_SEC)
    return start, max(start + 0.4, end)


def merge_rallies(windows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted((float(a), float(b)) for a, b in windows if b > a)
    merged: list[tuple[float, float]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + MERGE_GAP_SEC:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _ball_mask(hsv, width: int) -> np.ndarray:
    yellow = cv2.inRange(hsv, np.array(_YELLOW[0]), np.array(_YELLOW[1]))
    orange = cv2.inRange(hsv, np.array(_ORANGE[0]), np.array(_ORANGE[1]))
    lime = cv2.inRange(hsv, np.array(_LIME[0]), np.array(_LIME[1]))
    color = cv2.bitwise_or(cv2.bitwise_or(yellow, orange), lime)
    # Filmed court only. Sideline proof (match.mp4) has a neighbor court on the far right.
    x0, x1 = int(width * 0.04), int(width * 0.82)
    color[:, :x0] = 0
    color[:, x1:] = 0
    color[: int(hsv.shape[0] * 0.06), :] = 0
    color[int(hsv.shape[0] * 0.94) :, :] = 0
    return color


def _ball_candidates(frame, prev_gray):
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if prev_gray is None:
        return [], gray
    motion = cv2.absdiff(gray, prev_gray)
    _, motion = cv2.threshold(motion, 16, 255, cv2.THRESH_BINARY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_and(motion, _ball_mask(hsv, frame.shape[1]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scored = []
    height = frame.shape[0]
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if area < 5 or area > 340 or w > 30 or h > 30:
            continue
        if y < 8 or y + h > height - 8:
            continue
        ratio = w / max(1, h)
        if ratio > 1.9 or ratio < 0.5:
            continue
        peri = cv2.arcLength(contour, True)
        if peri < 8:
            continue
        circularity = (4.0 * np.pi * area) / (peri * peri)
        if circularity < 0.42:
            continue
        cx = (x + w / 2) / max(1, frame.shape[1])
        score = circularity / (1.0 + area / 90.0) * (1.2 - abs(cx - 0.5))
        scored.append((score, int(x + w / 2), int(y + h / 2)))
    scored.sort(reverse=True)
    return [(x, y) for _, x, y in scored[:4]], gray


def _detect_ball(frame, prev_gray):
    candidates, gray = _ball_candidates(frame, prev_gray)
    return (candidates[0] if candidates else None), gray


def _associate(track: list[tuple[float, int, int]], timestamp: float, x: int, y: int) -> float | None:
    t0, x0, y0 = track[-1]
    dt = timestamp - t0
    if dt <= 0 or dt > 0.40:
        return None
    if timestamp - track[0][0] > MAX_FLIGHT_SPAN:
        return None
    dist = ((x - x0) ** 2 + (y - y0) ** 2) ** 0.5
    if len(track) >= 2:
        t1, x1, y1 = track[-2]
        dt_prev = max(0.02, t0 - t1)
        pred_x = x0 + (x0 - x1) * (dt / dt_prev)
        pred_y = y0 + (y0 - y1) * (dt / dt_prev)
        miss = ((x - pred_x) ** 2 + (y - pred_y) ** 2) ** 0.5
        if miss <= 120:
            return miss
        if 40 <= dist <= 200 and dist / dt >= 90:
            return 140 + dist
        return None
    if 40 <= dist <= 260 and dist / dt >= 70:
        return dist
    return None


def _flights(frame_hits: list[tuple[float, list[tuple[int, int]]]], tuning: dict | None = None) -> list[dict]:
    if not frame_hits:
        return []
    tune = tracker_tuning(tuning)
    tracks: list[list[tuple[float, int, int]]] = []
    for timestamp, candidates in frame_hits:
        used: set[int] = set()
        for track in reversed(tracks[-8:]):
            best_i = None
            best_cost = 1e9
            for i, (x, y) in enumerate(candidates):
                if i in used:
                    continue
                cost = _associate(track, timestamp, x, y)
                if cost is not None and cost < best_cost:
                    best_cost = cost
                    best_i = i
            if best_i is not None:
                x, y = candidates[best_i]
                track.append((timestamp, x, y))
                used.add(best_i)
        for i, (x, y) in enumerate(candidates):
            if i not in used:
                tracks.append([(timestamp, x, y)])

    flights = []
    for track in tracks:
        if len(track) < MIN_SAMPLES:
            continue
        span = track[-1][0] - track[0][0]
        if span < MIN_FLIGHT_SPAN:
            continue
        path = 0.0
        speeds = []
        for i in range(1, len(track)):
            dx = track[i][1] - track[i - 1][1]
            dy = track[i][2] - track[i - 1][2]
            dt = max(0.01, track[i][0] - track[i - 1][0])
            step = (dx * dx + dy * dy) ** 0.5
            path += step
            speeds.append(step / dt)
        travel = ((track[-1][1] - track[0][1]) ** 2 + (track[-1][2] - track[0][2]) ** 2) ** 0.5
        # In-place bounce: lots of path, almost no travel. A serve travels.
        if travel < tune["min_travel_px"] or path < MIN_PATH_PX:
            continue
        if path / max(travel, 1.0) > MAX_PATH_TRAVEL:
            continue
        median_speed = float(np.median(speeds)) if speeds else 0.0
        if median_speed < tune["min_speed_px"]:
            continue
        coherent = 0
        for i in range(2, len(track)):
            v1x = track[i - 1][1] - track[i - 2][1]
            v1y = track[i - 1][2] - track[i - 2][2]
            v2x = track[i][1] - track[i - 1][1]
            v2y = track[i][2] - track[i - 1][2]
            if v1x * v2x + v1y * v2y >= 0:
                coherent += 1
        if coherent / max(1, len(track) - 2) < 0.48:
            continue
        reversals = 0
        prev_dy = 0.0
        for i in range(1, len(track)):
            dy = track[i][2] - track[i - 1][2]
            if prev_dy and dy and (prev_dy > 14 and dy < -14 or prev_dy < -14 and dy > 14):
                reversals += 1
            if abs(dy) > 10:
                prev_dy = dy
        if reversals / max(span, 0.01) > MAX_REVERSALS_PER_SEC:
            continue
        last = track[-1]
        first = track[0]
        flights.append({
            "start": first[0],
            "end": last[0],
            "span": span,
            "travel": travel,
            "path": path,
            "speed": median_speed,
            "last_xy": (last[1], last[2]),
            "first_xy": (first[1], first[2]),
            "shot_count": max(1, reversals + 1),
            "points": track,
        })
    return _nms_flights(flights)


def _nms_flights(flights: list[dict]) -> list[dict]:
    """One ball at a time: keep the longer-travel track when two overlap."""
    ranked = sorted(flights, key=lambda item: (-item["travel"], -item["span"]))
    kept: list[dict] = []
    for flight in ranked:
        overlap = False
        for other in kept:
            latest_start = max(flight["start"], other["start"])
            earliest_end = min(flight["end"], other["end"])
            shared = earliest_end - latest_start
            if shared > 0.25 * min(flight["span"], other["span"]):
                overlap = True
                break
        if not overlap:
            kept.append(flight)
    return sorted(kept, key=lambda item: item["start"])


def _split_long(windows: list[tuple[float, float]], flights: list[dict]) -> list[tuple[float, float]]:
    """If a merge ballooned past a real rally length, cut at the quietest inner gap."""
    out: list[tuple[float, float]] = []
    for start, end in windows:
        if end - start <= MAX_RALLY_SEC:
            out.append((start, end))
            continue
        members = [f for f in flights if f["end"] >= start - 0.05 and f["start"] <= end + 0.05]
        members = sorted(members, key=lambda item: item["start"])
        if len(members) < 2:
            out.append((start, end))
            continue
        best_gap = 0.0
        split_at = None
        for i in range(1, len(members)):
            gap = members[i]["start"] - members[i - 1]["end"]
            if gap > best_gap:
                best_gap = gap
                split_at = i
        if split_at is None or best_gap < 0.28:
            out.append((start, min(start + MAX_RALLY_SEC, end)))
            continue
        left = (start, members[split_at - 1]["end"])
        right = (members[split_at]["start"], end)
        out.extend(_split_long([left, right], flights))
    return out


def _small_blob_candidates(frame, prev_gray):
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if prev_gray is None:
        return [], gray
    motion = cv2.absdiff(gray, prev_gray)
    _, motion = cv2.threshold(motion, 18, 255, cv2.THRESH_BINARY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_and(motion, _ball_mask(hsv, frame.shape[1]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    width = frame.shape[1]
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if area < 6 or area > 90 or w > 18 or h > 18:
            continue
        if w / max(1, h) > 1.7 or h / max(1, w) > 1.7:
            continue
        if x > width * 0.78:
            continue
        found.append((int(x + w / 2), int(y + h / 2)))
    return found, gray


def _court_shots(frame_hits: list[tuple[float, list[tuple[int, int]]]], width: int, height: int):
    """Keep a ball that travels the length of the court. Walking and a pickup do not."""
    tracks: list[list[tuple[float, int, int]]] = []
    active: list[list[tuple[float, int, int]]] = []
    for timestamp, candidates in frame_hits:
        still: list[list[tuple[float, int, int]]] = []
        for track in active:
            if timestamp - track[-1][0] > 0.45:
                tracks.append(track)
            else:
                still.append(track)
        active = still
        used: set[int] = set()
        for track in active:
            best_i = None
            best_dist = 90.0
            for index, (x, y) in enumerate(candidates):
                if index in used:
                    continue
                dist = ((x - track[-1][1]) ** 2 + (y - track[-1][2]) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_i = index
            if best_i is not None:
                x, y = candidates[best_i]
                track.append((timestamp, x, y))
                used.add(best_i)
        for index, (x, y) in enumerate(candidates):
            if index not in used:
                active.append([(timestamp, x, y)])
    tracks.extend(active)

    shots = []
    for track in tracks:
        if _is_depth_shot(track, width, height) or _is_cross_shot(track, width, height):
            shots.append(_as_shot(track))
    return shots, tracks


def _as_shot(track: list[tuple[float, int, int]]) -> dict:
    dy = track[-1][2] - track[0][2]
    dx = track[-1][1] - track[0][1]
    span = track[-1][0] - track[0][0]
    return {
        "start": track[0][0],
        "end": track[-1][0],
        "span": span,
        "travel": (dx * dx + dy * dy) ** 0.5,
        "path": abs(dy) + abs(dx),
        "speed": abs(dy) / max(span, 0.01),
        "last_xy": (track[-1][1], track[-1][2]),
        "first_xy": (track[0][1], track[0][2]),
        "shot_count": 1,
        "points": track,
    }


def _y_forward(track: list[tuple[float, int, int]], dy: float) -> float:
    forward = 0
    for index in range(1, len(track)):
        step_y = track[index][2] - track[index - 1][2]
        if (dy < 0 and step_y < 8) or (dy > 0 and step_y > -8):
            forward += 1
    return forward / (len(track) - 1)


def _is_depth_shot(track: list[tuple[float, int, int]], width: int, height: int) -> bool:
    """A ball that travels from one baseline toward the other, on this court."""
    if len(track) < 6:
        return False
    span = track[-1][0] - track[0][0]
    if span < 0.6 or span > 4.0:
        return False
    dy = track[-1][2] - track[0][2]
    dx = track[-1][1] - track[0][1]
    if abs(dy) < 0.25 * height or abs(dy) < abs(dx):
        return False
    if _y_forward(track, dy) < 0.62:
        return False
    ys = [point[2] for point in track]
    xs = [point[1] for point in track]
    if min(ys) < height * 0.18:
        return False
    return width * 0.08 <= min(xs) and max(xs) <= width * 0.72


def _is_cross_shot(track: list[tuple[float, int, int]], width: int, height: int) -> bool:
    """A serve that leaves the right side of this court and flies to the far side.

    The short 0:22 point never makes a pure up-and-down track, but the ball
    does travel into the middle of the court. A pickup stays on one side.
    """
    if len(track) < 8:
        return False
    span = track[-1][0] - track[0][0]
    if span < 0.6 or span > 3.2:
        return False
    dy = track[-1][2] - track[0][2]
    dx = track[-1][1] - track[0][1]
    if dy > -0.28 * height or abs(dx) < 0.28 * height:
        return False
    if _y_forward(track, dy) < 0.60:
        return False
    ys = [point[2] for point in track]
    xs = [point[1] for point in track]
    if min(ys) < height * 0.18:
        return False
    return max(xs) > width * 0.70 and min(xs) < width * 0.58


def _is_short_net(track: list[tuple[float, int, int]], width: int, height: int) -> bool:
    """The last ball of a rally dropping into the net. Too short to start a point."""
    if len(track) < 6:
        return False
    span = track[-1][0] - track[0][0]
    if span < 0.40 or span > 1.6:
        return False
    dy = track[-1][2] - track[0][2]
    dx = track[-1][1] - track[0][1]
    if abs(dy) < 0.15 * height or abs(dy) < abs(dx) * 1.5:
        return False
    ys = [point[2] for point in track]
    xs = [point[1] for point in track]
    if min(ys) < height * 0.18:
        return False
    if min(xs) < width * 0.08 or max(xs) > width * 0.78:
        return False
    return height * 0.45 <= track[-1][2] <= height * 0.62


def _group_shots(shots: list[dict], gap: float = 1.6) -> list[tuple[float, float, list[dict]]]:
    grouped: list[tuple[float, float, list[dict]]] = []
    for shot in sorted(shots, key=lambda item: item["start"]):
        if grouped and shot["start"] <= grouped[-1][1] + gap:
            start, end, members = grouped[-1]
            members.append(shot)
            grouped[-1] = (start, max(end, shot["end"]), members)
        else:
            grouped.append((shot["start"], shot["end"], [shot]))
    return grouped


def _extend_rallies(grouped, tracks, width: int, height: int):
    """Keep a rally open until the ball drops into the net, once the rally is already real.

    A two-second net point is left alone. Extending those pulls in the pickup afterwards.
    """
    grouped = [[start, end, members] for start, end, members in grouped]
    extenders = [track for track in tracks if _is_short_net(track, width, height)]
    changed = True
    while changed:
        changed = False
        for track in extenders:
            start = track[0][0]
            end = track[-1][0]
            for rally in grouped:
                if start < rally[1] - 0.05 or rally[1] - rally[0] < 4.0:
                    continue
                nxt = min((item[0] for item in grouped if item[0] > rally[0] + 0.2), default=1e9)
                gap = start - rally[1]
                if 0 <= gap <= 3.2 and end < nxt - 1.2:
                    rally[2].append(_as_shot(track))
                    rally[1] = max(rally[1], end)
                    changed = True
    return [(rally[0], rally[1], rally[2]) for rally in grouped]


def _optic_candidates(frame):
    """Bright indoor ball on a behind-the-baseline camera. The sideline mask misses it."""
    height, width = frame.shape[:2]
    small = cv2.resize(frame, (max(1, width // 2), max(1, height // 2)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((36, 70, 190)), np.array((56, 175, 255)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    small_h, small_w = small.shape[:2]
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if area < 3 or area > 80 or max(w, h) > 14:
            continue
        cx = x + w / 2
        cy = y + h / 2
        if cx < small_w * 0.12 or cx > small_w * 0.94 or cy < small_h * 0.08 or cy > small_h * 0.86:
            continue
        found.append((cx * (width / small_w), cy * (height / small_h)))
    return found[:8]


def _optic_shots(frame_hits: list[tuple[float, list[tuple[float, float]]]], width: int) -> list[dict]:
    """Shots of the bright ball. A light on the back wall does not travel."""
    tracks: list[list[tuple[float, float, float]]] = []
    active: list[list[tuple[float, float, float]]] = []
    for timestamp, candidates in frame_hits:
        still = []
        for track in active:
            if timestamp - track[-1][0] > 0.45:
                tracks.append(track)
            else:
                still.append(track)
        active = still
        used: set[int] = set()
        for track in active:
            best_i = None
            best_dist = 80.0
            px, py = track[-1][1], track[-1][2]
            for index, (x, y) in enumerate(candidates):
                if index in used:
                    continue
                dist = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_i = index
            if best_i is not None:
                x, y = candidates[best_i]
                track.append((timestamp, x, y))
                used.add(best_i)
        for index, (x, y) in enumerate(candidates):
            if index not in used:
                active.append([(timestamp, x, y)])
    tracks.extend(active)

    shots = []
    for track in tracks:
        if len(track) < 3:
            continue
        span = track[-1][0] - track[0][0]
        if span < 0.18 or span > 1.8:
            continue
        dx = track[-1][1] - track[0][1]
        dy = track[-1][2] - track[0][2]
        travel = (dx * dx + dy * dy) ** 0.5
        if travel < 55 or travel / span < 90:
            continue
        if track[0][1] < width * 0.19 and track[-1][1] < width * 0.26:
            continue
        shot = _as_shot([(point[0], int(point[1]), int(point[2])) for point in track])
        shot["kind"] = "optic"
        shot["speed"] = travel / span
        shot["travel"] = travel
        shots.append(shot)
    return shots


def _accept_optic_rally(members: list[dict], width: int) -> bool:
    """Keep a real point. One slow flash between points is not a rally."""
    scale = width / 1920.0 if width else 1.0
    travel = sum(float(item["travel"]) for item in members)
    fast = max(float(item["speed"]) for item in members)
    if len(members) >= 2 and travel >= 190 * scale:
        return True
    return len(members) == 1 and fast >= 360 * scale and travel >= 145 * scale


def _merge_grouped(groups):
    ordered = sorted(groups, key=lambda item: item[0])
    merged = []
    for start, end, members in ordered:
        if merged and start <= merged[-1][1] + 0.4:
            prev = merged[-1]
            prev[1] = max(prev[1], end)
            prev[2].extend(members)
        else:
            merged.append([start, end, list(members)])
    return [(item[0], item[1], item[2]) for item in merged]


def _guess_outcome(flight: dict, width: int, height: int) -> str:
    x, y = flight["last_xy"]
    # Ball finishes on the far side of the net, in the opponent court: the hitter won the point.
    if y <= height * 0.36 and width * 0.12 <= x <= width * 0.78:
        return "In"
    # Dying on the net band.
    if 0.38 * height <= y <= 0.58 * height:
        return "Into Net"
    if x < width * 0.08 or x > width * 0.78 or y < height * 0.08 or y > height * 0.90:
        return "Out"
    return "Out"


def _shot_type(count: int) -> str:
    if count <= 1:
        return "Serve"
    if count == 2:
        return "Return"
    if count == 3:
        return "3rd Shot"
    return "In-play"


def detect_rallies(video_path: str | Path, on_progress=None, tuning: dict | None = None) -> dict:
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"rallies": [], "duration_sec": 0.0, "width": 0, "height": 0}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = frame_count / fps if frame_count else 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    step = max(1, int(round(fps / 15.0)))
    prev = None
    hits: list[tuple[float, list[tuple[int, int]]]] = []
    optic_hits: list[tuple[float, list[tuple[float, float]]]] = []
    index = 0
    last_pct = -1
    while True:
        if index % step == 0:
            ok, frame = cap.read()
            if not ok:
                break
            candidates, prev = _small_blob_candidates(frame, prev)
            optic = _optic_candidates(frame)
            if candidates:
                hits.append((index / fps, candidates))
            if optic:
                optic_hits.append((index / fps, optic))
            pct = int((index / max(1, frame_count)) * 100)
            if on_progress and pct >= last_pct + 5:
                last_pct = pct
                on_progress(min(0.95, index / max(1, frame_count)), f"Finding rallies {pct}%")
        else:
            if not cap.grab():
                break
        index += 1
    cap.release()

    shots, tracks = _court_shots(hits, width, height)
    optic_shots = _optic_shots(optic_hits, width)
    depth_grouped = _extend_rallies(_group_shots(shots), tracks, width, height)
    optic_grouped = [
        group for group in _group_shots(optic_shots, gap=2.2)
        if _accept_optic_rally(group[2], width)
    ]
    grouped = _merge_grouped([*depth_grouped, *optic_grouped])
    rallies = []
    for start, end, members in grouped:
        last = max(members, key=lambda item: item["end"])
        shot_count = sum(int(item["shot_count"]) for item in members)
        rallies.append({
            "serve_start_sec": round(start, 2),
            "ball_dead_sec": round(end, 2),
            "shot_count": int(max(1, shot_count)),
            "last_xy": last["last_xy"],
            "last_outcome": _guess_outcome(last, width, height),
            "last_shot_type": _shot_type(int(shot_count)),
        })
    if on_progress:
        on_progress(1.0, f"Found {len(rallies)} rallies")
    return {
        "rallies": rallies,
        "duration_sec": round(duration, 2),
        "width": width,
        "height": height,
        "flight_count": len(shots) + len(optic_shots),
    }


_YOLO = None


def _yolo():
    global _YOLO
    if _YOLO is None:
        from ultralytics import YOLO
        model_path = Path(__file__).resolve().parents[1] / "yolo11n.pt"
        _YOLO = YOLO(str(model_path if model_path.exists() else "yolo11n.pt"))
    return _YOLO


def last_hitter_slot(video_path: str | Path, at_sec: float, last_xy: tuple[int, int] | None) -> str:
    """Pick Far/Near Left/Right from people in the frame at ball-dead time."""
    try:
        model = _yolo()
    except Exception:
        return "Near-Left"
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(at_sec * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return "Near-Left"
    height = frame.shape[0]
    result = model(frame, classes=[0], conf=0.28, imgsz=320, verbose=False)[0]
    people = []
    for box in result.boxes.xyxy:
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        if (y2 - y1) < height * 0.12:
            continue
        people.append({"cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2, "y2": y2})
    if not people:
        return "Near-Left"
    people.sort(key=lambda p: p["cy"])
    far = sorted(people[: max(1, len(people) // 2)], key=lambda p: p["cx"])
    near = sorted(people[max(1, len(people) // 2) :], key=lambda p: p["cx"])
    slots = []
    if far:
        slots.append(("Far-Left", far[0]))
        slots.append(("Far-Right", far[-1] if len(far) > 1 else far[0]))
    if near:
        slots.append(("Near-Left", near[0]))
        slots.append(("Near-Right", near[-1] if len(near) > 1 else near[0]))
    if last_xy is None:
        return slots[-1][0] if slots else "Near-Left"
    bx, by = last_xy
    best = min(slots, key=lambda item: (item[1]["cx"] - bx) ** 2 + (item[1]["cy"] - by) ** 2)
    return best[0]
