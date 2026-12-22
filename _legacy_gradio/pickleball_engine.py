import sys
import cv2
import numpy as np
import subprocess
import os
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from ultralytics import YOLO

from court_geometry import (
    COURT_W_FT,
    COURT_L_FT,
    FAR_NVZ_Y_FT,
    NET_Y_FT,
    NEAR_NVZ_Y_FT,
    CENTER_X_FT,
    compute_homography,
    pixel_to_court,
    court_to_pixel,
    build_court_airspace_mask,
    draw_green_court_overlay,
)

# Load YOLO11 Nano once globally (runs fast on laptop CPU)
YOLO_MODEL = YOLO("yolo11n.pt")

SLOTS = ["Far-Left", "Far-Right", "Near-Left", "Near-Right"]


def _extract_torso_hist(frame_bgr, bbox):
    """Extracts normalized HSV color histogram from a player's shirt/torso for identity locking."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    tx1 = max(0, x1 + int(bw * 0.22))
    tx2 = min(w_img, x2 - int(bw * 0.22))
    ty1 = max(0, y1 + int(bh * 0.16))
    ty2 = min(h_img, y1 + int(bh * 0.52))
    if tx2 <= tx1 or ty2 <= ty1:
        return np.zeros((16 * 8,), dtype=np.float32)

    patch = cv2.cvtColor(frame_bgr[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([patch], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten().astype(np.float32)


def _detect_court_people(frame_bgr, H):
    """Detects persons via YOLO11n and keeps ONLY those standing inside your calibrated court."""
    results = YOLO_MODEL(frame_bgr, classes=[0], conf=0.30, imgsz=640, verbose=False)
    detections = []
    for box in results[0].boxes.xyxy.tolist():
        x1, y1, x2, y2 = box
        foot_px = ((x1 + x2) / 2.0, y2)
        cx_ft, cy_ft = pixel_to_court(foot_px, H)

        # Strict court filter: discards neighboring courts and spectators completely
        if -3.5 <= cx_ft <= COURT_W_FT + 3.5 and -5.0 <= cy_ft <= COURT_L_FT + 7.0:
            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "court_xy": (cx_ft, cy_ft),
                    "hist": _extract_torso_hist(frame_bgr, box),
                }
            )
    return detections


def detect_initial_players(frame_bgr, corners_px, custom_names=None):
    """
    Locks onto the 4 active players inside the court on setup frame and assigns them
    to Far-Left, Far-Right, Near-Left, Near-Right.
    """
    H, _ = compute_homography(corners_px)
    dets = _detect_court_people(frame_bgr, H)

    far = sorted([d for d in dets if d["court_xy"][1] < NET_Y_FT], key=lambda d: d["court_xy"][0])[:2]
    near = sorted([d for d in dets if d["court_xy"][1] >= NET_Y_FT], key=lambda d: d["court_xy"][0])[:2]

    assigned = []
    mapping = [
        ("Far-Left", far[0] if len(far) > 0 else None),
        ("Far-Right", far[1] if len(far) > 1 else None),
        ("Near-Left", near[0] if len(near) > 0 else None),
        ("Near-Right", near[1] if len(near) > 1 else None),
    ]
    for slot, det in mapping:
        if det is not None:
            name = (custom_names or {}).get(slot, "").strip() or slot
            assigned.append(
                {
                    "slot": slot,
                    "name": name,
                    "side": "Far" if slot.startswith("Far") else "Near",
                    "init_side_x": "Left" if slot.endswith("Left") else "Right",
                    "bbox": det["bbox"],
                    "court_xy": det["court_xy"],
                    "hist": det["hist"],
                }
            )
    return assigned


class PersistentPlayerTracker:
    """Locks 4 named players across the entire match using 2D court proximity + jersey color."""

    def __init__(self, initial_players):
        self.players = [dict(p) for p in initial_players]

    def update(self, frame_bgr, H):
        dets = _detect_court_people(frame_bgr, H)
        if not self.players or not dets:
            return self.players

        cost = np.zeros((len(self.players), len(dets)), dtype=np.float32)
        for i, p in enumerate(self.players):
            px, py = p["court_xy"]
            for j, d in enumerate(dets):
                dx, dy = d["court_xy"]
                dist_ft = np.hypot(dx - px, dy - py)
                # Strong penalty for crossing the net (players never jump across the net)
                net_pen = 50.0 if ((py < NET_Y_FT) != (dy < NET_Y_FT)) else 0.0
                # Shirt appearance distance (Bhattacharyya distance in [0, 1])
                color_dist = cv2.compareHist(p["hist"], d["hist"], cv2.HISTCMP_BHATTACHARYYA)
                cost[i, j] = dist_ft * 0.7 + color_dist * 12.0 + net_pen

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 22.0:
                self.players[r]["bbox"] = dets[c]["bbox"]
                self.players[r]["court_xy"] = dets[c]["court_xy"]
                # Slow exponential update of shirt histogram to handle lighting shifts
                self.players[r]["hist"] = 0.90 * self.players[r]["hist"] + 0.10 * dets[c]["hist"]

        return self.players

    def nearest_player(self, court_xy, required_side=None):
        best_p, best_d = None, 999.0
        for p in self.players:
            if required_side and p["side"] != required_side:
                continue
            d = np.hypot(p["court_xy"][0] - court_xy[0], p["court_xy"][1] - court_xy[1])
            if d < best_d:
                best_d = d
                best_p = p
        return best_p, best_d


def _court_zone(y_ft):
    if y_ft <= 6.0 or y_ft >= 38.0:
        return "Baseline"
    if 13.5 <= y_ft <= 30.5:
        return "Kitchen"
    return "Transition"


def _classify_shot(shot_num, from_xy, to_xy, speed_ft_s, arc_px, dt_prev, hitter_obj):
    """Classifies shot using PB Vision-aligned pickleball rules."""
    fx, fy = from_xy
    tx, ty = to_xy
    from_zone = _court_zone(fy)
    to_zone = _court_zone(ty)

    if shot_num == 1:
        return "Serve"
    if shot_num == 2:
        return "Return"

    # Special geometric shots
    if fx < -0.5 or fx > COURT_W_FT + 0.5:
        if 14.0 <= fy <= 30.0:
            return "ATP / Erne"

    # 3rd Shot Split (Drop vs Drive vs Hybrid vs Lob)
    if shot_num == 3:
        if arc_px >= 65 and (ty <= 8.0 or ty >= 36.0):
            return "3rd Shot Lob"
        if speed_ft_s >= 34.0 and arc_px < 28:
            return "3rd Shot Drive"
        if speed_ft_s <= 24.0 and (14.0 <= ty <= 30.0):
            return "3rd Shot Drop"
        return "3rd Shot Hybrid"

    # Hands Battle (rapid consecutive kitchen volleys)
    if dt_prev is not None and dt_prev < 0.72 and from_zone == "Kitchen" and speed_ft_s >= 22.0:
        return "Hands Battle"

    # Lob
    if arc_px >= 68 and (ty <= 8.5 or ty >= 35.5):
        return "Lob"

    # Overhead Smash / Putaway
    if speed_ft_s >= 42.0 and from_zone in ("Kitchen", "Transition") and arc_px < 18:
        return "Overhead Smash"

    # Kitchen Soft vs Attack / Poach
    if from_zone == "Kitchen":
        if speed_ft_s <= 20.0 and to_zone == "Kitchen":
            return "Dink"
        if speed_ft_s >= 26.0:
            # Check if hitter crossed center line from their starting side
            crossed = (
                (hitter_obj["init_side_x"] == "Left" and fx > CENTER_X_FT + 1.5)
                or (hitter_obj["init_side_x"] == "Right" and fx < CENTER_X_FT - 1.5)
            )
            return "Speed-Up (Poach)" if crossed else "Speed-Up / Attack"
        return "Dink"

    # Transition Zone: Reset vs Drive
    if from_zone == "Transition":
        if speed_ft_s <= 23.0 and to_zone == "Kitchen":
            return "Reset"
        return "Drive / Attack"

    # Backcourt after shot 3
    if speed_ft_s <= 24.0 and to_zone == "Kitchen":
        return "Drop / Reset"
    return "Drive"


def _diagnose_mistake(last_shot, tail_pts):
    """Determines whether the rally ended Into Net, Out Long, Out Wide, or Winner/Double Bounce."""
    if not tail_pts:
        return "Unknown"

    end_pt = tail_pts[-1]
    ex, ey = end_pt["court_xy"]
    hitter_side = last_shot["hitter_side"]

    # Check if ball died on or right at the net without crossing cleanly
    if hitter_side == "Near":
        if ey >= NET_Y_FT - 2.0 and ey <= NEAR_NVZ_Y_FT + 1.5:
            return "Into Net"
        if ey < -0.4:
            return "Out Long"
        if ex < -0.4 or ex > COURT_W_FT + 0.4:
            return "Out Wide"
    else:
        if ey <= NET_Y_FT + 2.0 and ey >= FAR_NVZ_Y_FT - 1.5:
            return "Into Net"
        if ey > COURT_L_FT + 0.4:
            return "Out Long"
        if ex < -0.4 or ex > COURT_W_FT + 0.4:
            return "Out Wide"

    # Check net stall: abrupt forward velocity drop near Y = 22
    near_net_pts = [p for p in tail_pts if 19.0 <= p["court_xy"][1] <= 25.0]
    if len(near_net_pts) >= 2:
        dy_total = abs(near_net_pts[-1]["court_xy"][1] - near_net_pts[0]["court_xy"][1])
        if dy_total < 2.2:
            return "Into Net"

    return "Double Bounce / Winner"


# Each stage owns a slice of one 0–100% bar. Stage 3 is the long frame scan.
_STAGE_SPANS = (
    (0.00, 0.05, "Stage 1/4: Court homography & airspace"),
    (0.05, 0.12, "Stage 2/4: Player tracking"),
    (0.12, 0.80, "Stage 3/4: Ball tracking"),
    (0.80, 1.00, "Stage 4/4: Rally state & export"),
)


class _PipelineProgress:
    """One percentage bar for the Gradio UI (via tqdm) and the terminal."""

    def __init__(self, progress=None):
        self.progress = progress
        self.ui = False
        if progress is not None:
            callback = getattr(progress, "_progress_callback", None)
            if callback is not None:
                try:
                    self.ui = callback() is not None
                except Exception:
                    self.ui = False
        self.pbar = tqdm(
            total=1000,
            desc=_STAGE_SPANS[0][2],
            unit="%",
            leave=True,
            file=sys.stderr,
        )
        self.stage = -1
        self._last_pct = -1
        self._done = False

    def _tracked(self):
        if not self.ui or self.progress is None:
            return None
        for tracked in getattr(self.progress, "iterables", []):
            if getattr(tracked, "_tqdm", None) is self.pbar:
                return tracked
        return None

    def _push(self, fraction, desc, newline=False):
        fraction = max(0.0, min(1.0, float(fraction)))
        target = int(round(fraction * 1000))
        pct = int(round(fraction * 100))
        tracked = self._tracked()
        if tracked is not None:
            tracked.desc = desc
        self.pbar.set_description_str(desc, refresh=False)
        delta = target - int(self.pbar.n)
        if delta > 0:
            self.pbar.update(delta)
        elif self.ui and self.progress is not None and tracked is not None:
            try:
                self.progress.update(0)
            except Exception:
                pass
        elif self.ui and self.progress is not None and tracked is None:
            self.progress(fraction, desc=desc)
        elif not self.ui and delta <= 0:
            self.pbar.set_description_str(desc, refresh=True)
        if not self.ui:
            return
        if pct == self._last_pct and not newline:
            return
        self._last_pct = pct
        width = 30
        filled = int(width * fraction)
        bar = "#" * filled + "-" * (width - filled)
        end = "\n" if newline else ""
        sys.stderr.write(f"\r{desc:<46} {pct:3d}% |{bar}|{end}")
        sys.stderr.flush()

    def begin(self, stage_index):
        if self._done:
            return
        if self.stage >= 0:
            _, end, desc = _STAGE_SPANS[self.stage]
            self._push(end, desc, newline=True)
        self.stage = stage_index
        start, _, desc = _STAGE_SPANS[stage_index]
        self._push(start, desc)

    def tick(self, within):
        if self._done or self.stage < 0:
            return
        start, end, desc = _STAGE_SPANS[self.stage]
        within = max(0.0, min(1.0, float(within)))
        self._push(start + (end - start) * within, desc)

    def finish(self):
        if self._done:
            return
        self._push(1.0, _STAGE_SPANS[-1][2], newline=True)
        self.pbar.close()
        self._done = True

    def abort(self):
        if self._done:
            return
        sys.stderr.write("\n")
        sys.stderr.flush()
        self.pbar.close()
        self._done = True


def export_clips(video_path, intervals, output_path, on_progress=None):
    """Uses FFmpeg to cut exact rally windows and merge cleanly for iPhone Safari playback."""
    if not intervals:
        if on_progress:
            on_progress(1.0)
        return None

    clip_files = []
    steps = len(intervals) + 1
    for i, (start, end) in enumerate(intervals):
        if on_progress:
            on_progress(i / steps)
        clip_name = f"_tmp_pb_clip_{i}.mp4"
        dur = max(0.3, end - start)
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start:.2f}",
            "-i", video_path,
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            clip_name,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(clip_name):
            clip_files.append(clip_name)

    if not clip_files:
        if on_progress:
            on_progress(1.0)
        return None

    if on_progress:
        on_progress(len(intervals) / steps)
    list_file = "_tmp_pb_concat.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for c in clip_files:
            f.write(f"file '{os.path.abspath(c)}'\n")

    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", "-movflags", "+faststart", output_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    for c in clip_files:
        if os.path.exists(c):
            os.remove(c)
    if os.path.exists(list_file):
        os.remove(list_file)

    if on_progress:
        on_progress(1.0)
    return output_path


def analyze_match(
    video_path,
    corners_px,
    player_names_dict,
    post_dead_sec=1.5,
    pre_serve_sec=1.0,
    render_debug=False,
    proc_w=960,
    progress=None,
):
    """
    Full 4-Stage Visual Pipeline (Zero Audio):
      1. Locked Green Court Homography & Airspace Mask
      2. Persistent 4-Player Tracking with Custom Names
      3. 30 FPS Temporal Ball Tracking & Physics Validation
      4. Visual Rally State Machine + Shot/Mistake Classification
    """
    cap = cv2.VideoCapture(video_path)
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_dur = total_frames / orig_fps

    # Sample ball at up to 30 FPS (0.033s precision), players at ~10 FPS for laptop CPU speed
    ball_step = max(1, int(round(orig_fps / 30.0)))
    player_every_n = max(1, int(round(30.0 / 10.0)))

    print(f"Running 4-stage visual analysis on {total_dur:.1f}s video ({orig_fps:.1f} FPS)...")
    prog = _PipelineProgress(progress)
    completed = False
    try:
        prog.begin(0)
        H, H_inv = compute_homography(corners_px)
        ret, first_raw = cap.read()
        if not ret:
            cap.release()
            raise RuntimeError("Could not read video frames.")

        h0, w0 = first_raw.shape[:2]
        proc_h = int(h0 * proc_w / w0)
        first_small = cv2.resize(first_raw, (proc_w, proc_h))
        airspace_mask, _ = build_court_airspace_mask(proc_w, proc_h, H_inv)
        prog.tick(1.0)

        prog.begin(1)
        init_players = detect_initial_players(first_small, corners_px, player_names_dict)
        tracker = PersistentPlayerTracker(init_players)
        prog.tick(1.0)

        # Reset to frame 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Optic yellow/lime pickleball HSV bounds (avoids orange/amber shirts)
        lower_ball = np.array([24, 45, 95])
        upper_ball = np.array([68, 255, 255])
        kernel = np.ones((3, 3), np.uint8)

        frame_buf = []
        ball_track = []  # List of dicts: {t, px, court_xy, speed_ft_s, players_snapshot}
        last_ball = None
        sample_idx = 0
        frame_idx = 0

        debug_writer = None
        debug_video_path = "debug_verification.mp4"
        if render_debug:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            debug_writer = cv2.VideoWriter(debug_video_path, fourcc, min(orig_fps, 30.0), (proc_w, proc_h))

        prog.begin(2)

        last_pct_bucket = -1
        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            if frame_idx % ball_step == 0:
                ret, raw = cap.retrieve()
                if not ret:
                    break

                small = cv2.resize(raw, (proc_w, proc_h))
                t = frame_idx / orig_fps

                # Update 4 named players every ~0.1s
                if sample_idx % player_every_n == 0:
                    curr_players = tracker.update(small, H)
                else:
                    curr_players = tracker.players

                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                frame_buf.append((t, small, gray, [dict(p) for p in curr_players]))

                if len(frame_buf) == 3:
                    ts_mid, bgr_mid, gray_mid, players_mid = frame_buf[1]
                    _, _, gray_prev, _ = frame_buf[0]
                    _, _, gray_next, _ = frame_buf[2]

                    # 3-frame temporal differencing inside strict court airspace mask
                    d1 = cv2.absdiff(gray_mid, gray_prev)
                    d2 = cv2.absdiff(gray_next, gray_mid)
                    motion = cv2.bitwise_and(
                        cv2.threshold(d1, 16, 255, cv2.THRESH_BINARY)[1],
                        cv2.threshold(d2, 16, 255, cv2.THRESH_BINARY)[1],
                    )
                    motion = cv2.bitwise_and(motion, airspace_mask)
                    motion = cv2.dilate(motion, kernel, iterations=1)

                    hsv_mid = cv2.cvtColor(bgr_mid, cv2.COLOR_BGR2HSV)
                    contours, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    candidates = []
                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if area < 6 or area > 520:
                            continue
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        if bw < 3 or bh < 3 or bw > 40 or bh > 40:
                            continue
                        if max(bw, bh) / max(1, min(bw, bh)) > 3.2:
                            continue

                        patch = hsv_mid[y : y + bh, x : x + bw]
                        hits = cv2.countNonZero(cv2.inRange(patch, lower_ball, upper_ball))
                        if hits >= max(2, int(0.10 * bw * bh)):
                            cx, cy = x + bw / 2.0, y + bh / 2.0
                            candidates.append((cx, cy, hits))

                    # Constant-velocity physics linker: pick candidate matching smooth ball flight
                    chosen = None
                    if candidates:
                        if last_ball is not None and (ts_mid - last_ball["t"]) <= 0.25:
                            dt = max(0.01, ts_mid - last_ball["t"])
                            pred_x = last_ball["px"][0] + last_ball["vx_px"] * dt
                            pred_y = last_ball["px"][1] + last_ball["vy_px"] * dt
                            scored = []
                            for cx, cy, hits in candidates:
                                d_pred = np.hypot(cx - pred_x, cy - pred_y)
                                d_last = np.hypot(cx - last_ball["px"][0], cy - last_ball["px"][1])
                                if 3.0 <= d_last <= 165.0 * (dt / 0.033 + 0.5):
                                    scored.append((d_pred, cx, cy))
                            if scored:
                                scored.sort(key=lambda s: s[0])
                                chosen = (scored[0][1], scored[0][2])
                        else:
                            # Start new trajectory candidate
                            candidates.sort(key=lambda c: c[2], reverse=True)
                            chosen = (candidates[0][0], candidates[0][1])

                    if chosen is not None:
                        c_xy = pixel_to_court(chosen, H)
                        if last_ball is not None and (ts_mid - last_ball["t"]) <= 0.25:
                            dt = max(0.01, ts_mid - last_ball["t"])
                            vx_px = (chosen[0] - last_ball["px"][0]) / dt
                            vy_px = (chosen[1] - last_ball["px"][1]) / dt
                            vx_ft = (c_xy[0] - last_ball["court_xy"][0]) / dt
                            vy_ft = (c_xy[1] - last_ball["court_xy"][1]) / dt
                            speed_ft = float(np.hypot(vx_ft, vy_ft))
                        else:
                            vx_px, vy_px, vx_ft, vy_ft, speed_ft = 0.0, 0.0, 0.0, 0.0, 0.0

                        pt_rec = {
                            "t": ts_mid,
                            "px": chosen,
                            "court_xy": c_xy,
                            "vx_px": vx_px,
                            "vy_px": vy_px,
                            "vy_ft": vy_ft,
                            "speed_ft_s": speed_ft,
                            "players": players_mid,
                        }
                        ball_track.append(pt_rec)
                        last_ball = pt_rec

                    if debug_writer is not None:
                        vis = draw_green_court_overlay(bgr_mid, corners_px, H_inv, players=players_mid, confirmed=True)
                        # Draw recent ball trail
                        recent = [b for b in ball_track[-12:] if ts_mid - b["t"] <= 0.45]
                        for k in range(1, len(recent)):
                            p1 = (int(recent[k - 1]["px"][0]), int(recent[k - 1]["px"][1]))
                            p2 = (int(recent[k]["px"][0]), int(recent[k]["px"][1]))
                            cv2.line(vis, p1, p2, (0, 255, 255), 2)
                        if chosen is not None:
                            cv2.circle(vis, (int(chosen[0]), int(chosen[1])), 7, (0, 0, 255), 2)
                        cv2.putText(vis, f"t = {ts_mid:.2f}s", (12, proc_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        debug_writer.write(vis)

                    frame_buf.pop(0)

                sample_idx += 1
            frame_idx += 1
            if total_frames:
                pct_bucket = frame_idx * 100 // total_frames
                if pct_bucket != last_pct_bucket:
                    last_pct_bucket = pct_bucket
                    prog.tick(frame_idx / total_frames)

        prog.tick(1.0)
        cap.release()
        if debug_writer is not None:
            debug_writer.release()

        prog.begin(3)
        # --- STAGE 4: VISUAL RALLY STATE MACHINE & SHOT/MISTAKE ANALYSIS ---
        # 1. Keep only flying ball points (speed > 6 ft/s) so stationary/rolling balls die immediately
        flying = [b for b in ball_track if b["speed_ft_s"] >= 6.0]

        # Segment flying points into candidate rally clusters separated by dead gaps (> 1.25s)
        clusters = []
        if flying:
            cur = [flying[0]]
            for pt in flying[1:]:
                if pt["t"] - cur[-1]["t"] <= 1.25:
                    cur.append(pt)
                else:
                    if len(cur) >= 6:
                        clusters.append(cur)
                    cur = [pt]
            if len(cur) >= 6:
                clusters.append(cur)

        rallies = []
        all_shots = []

        for clust in clusters:
            # Validate cluster via net crossings & direction reversals (blocks dead-time ball tosses!)
            net_crossings = 0
            for i in range(1, len(clust)):
                y_prev = clust[i - 1]["court_xy"][1]
                y_curr = clust[i]["court_xy"][1]
                if (y_prev < NET_Y_FT <= y_curr) or (y_prev > NET_Y_FT >= y_curr):
                    net_crossings += 1

            start_y = clust[0]["court_xy"][1]
            started_near_baseline = (start_y <= 9.0 or start_y >= 35.0)

            # Reject single slow toss-backs from the kitchen during dead time (e.g., 0:13-0:14)
            if net_crossings == 0:
                continue
            if net_crossings == 1 and not started_near_baseline and (clust[-1]["t"] - clust[0]["t"]) < 2.2:
                continue

            # Detect individual hits via Y-direction reversals (ball changes direction across court)
            hit_indices = [0]
            last_dir = 0
            for i in range(1, len(clust)):
                dy = clust[i]["court_xy"][1] - clust[i - 1]["court_xy"][1]
                if abs(dy) < 0.35:
                    continue
                cur_dir = 1 if dy > 0 else -1
                if last_dir != 0 and cur_dir != last_dir:
                    if clust[i]["t"] - clust[hit_indices[-1]]["t"] >= 0.25:
                        hit_indices.append(i)
                last_dir = cur_dir

            rally_id = len(rallies) + 1
            rally_shots = []

            for s_idx, h_i in enumerate(hit_indices):
                next_i = hit_indices[s_idx + 1] if (s_idx + 1) < len(hit_indices) else len(clust) - 1
                seg = clust[h_i : next_i + 1]
                if not seg:
                    continue

                start_pt = seg[0]
                end_pt = seg[-1]
                from_xy = start_pt["court_xy"]
                to_xy = end_pt["court_xy"]

                # Identify hitter by proximity on the hitter's side of the net
                hitter_side = "Far" if from_xy[1] < NET_Y_FT else "Near"
                tmp_tracker = PersistentPlayerTracker(start_pt["players"])
                hitter, _ = tmp_tracker.nearest_player(from_xy, required_side=hitter_side)
                if hitter is None:
                    hitter = {"name": f"{hitter_side} Player", "side": hitter_side, "init_side_x": "Left"}

                # Compute shot speed & vertical pixel arc (higher arc_px = higher lob/drop)
                dt_seg = max(0.05, end_pt["t"] - start_pt["t"])
                dist_ft = float(np.hypot(to_xy[0] - from_xy[0], to_xy[1] - from_xy[1]))
                avg_speed = dist_ft / dt_seg
                mid_y_px = min(p["px"][1] for p in seg)
                chord_y_px = (start_pt["px"][1] + end_pt["px"][1]) / 2.0
                arc_px = max(0.0, chord_y_px - mid_y_px)

                dt_prev = (start_pt["t"] - rally_shots[-1]["t"]) if rally_shots else None
                shot_type = _classify_shot(s_idx + 1, from_xy, to_xy, avg_speed, arc_px, dt_prev, hitter)

                shot_rec = {
                    "rally_id": rally_id,
                    "shot_num": s_idx + 1,
                    "t": round(start_pt["t"], 2),
                    "player": hitter["name"],
                    "hitter_side": hitter_side,
                    "shot_type": shot_type,
                    "from_zone": _court_zone(from_xy[1]),
                    "speed_mph": round(avg_speed * 0.6818, 1),
                }
                rally_shots.append(shot_rec)
                all_shots.append(shot_rec)

            last_shot = rally_shots[-1]
            tail_seg = clust[hit_indices[-1] :]
            mistake_type = _diagnose_mistake(last_shot, tail_seg)

            # Exact dead-ball timestamp is the last active flying ball frame (not +dead_gap!)
            active_start = clust[0]["t"]
            dead_time = clust[-1]["t"]

            clip_start = max(0.0, active_start - pre_serve_sec)
            clip_end = min(total_dur, dead_time + post_dead_sec)

            rallies.append(
                {
                    "rally_id": rally_id,
                    "active_start": round(active_start, 2),
                    "dead_time": round(dead_time, 2),
                    "clip_start": round(clip_start, 2),
                    "clip_end": round(clip_end, 2),
                    "shot_count": len(rally_shots),
                    "error_player": last_shot["player"],
                    "error_shot": last_shot["shot_type"],
                    "mistake_type": mistake_type,
                    "shots": rally_shots,
                }
            )

        # Merge only overlapping padded windows for the full trimmed highlight video
        merged_intervals = []
        for r in rallies:
            s, e = r["clip_start"], r["clip_end"]
            if merged_intervals and s <= merged_intervals[-1][1]:
                merged_intervals[-1] = (merged_intervals[-1][0], max(merged_intervals[-1][1], e))
            else:
                merged_intervals.append((s, e))

        prog.tick(0.25)
        trimmed_path = (
            export_clips(
                video_path,
                merged_intervals,
                "highlight_output.mp4",
                on_progress=lambda frac: prog.tick(0.25 + 0.75 * frac),
            )
            if merged_intervals
            else None
        )
        prog.tick(1.0)

        rally_rows = [
            [
                r["rally_id"],
                f"{r['active_start']:.2f}s",
                f"{r['dead_time']:.2f}s",
                f"{r['clip_start']:.1f}s - {r['clip_end']:.1f}s",
                r["shot_count"],
                r["error_player"],
                r["error_shot"],
                r["mistake_type"],
            ]
            for r in rallies
        ]

        shot_rows = [
            [
                s["rally_id"],
                s["shot_num"],
                f"{s['t']:.2f}s",
                s["player"],
                s["shot_type"],
                s["from_zone"],
                f"{s['speed_mph']} mph",
            ]
            for s in all_shots
        ]

        kept_total = sum(e - s for s, e in merged_intervals)
        summary = (
            f"Analyzed {total_dur:.1f}s match (Zero-Audio Visual Pipeline)\n"
            f"Rallies detected: {len(rallies)} | Total shots classified: {len(all_shots)}\n"
            f"Trimmed length: {kept_total:.1f}s (Cut {max(0.0, total_dur - kept_total):.1f}s of dead time)"
        )

        completed = True
        return {
            "rallies": rallies,
            "shots": all_shots,
            "summary": summary,
            "trimmed_video": trimmed_path,
            "debug_video": debug_video_path if (render_debug and os.path.exists(debug_video_path)) else None,
            "rally_rows": rally_rows,
            "shot_rows": shot_rows,
        }
    finally:
        if completed:
            prog.finish()
        else:
            prog.abort()


def filter_and_export_mistakes(video_path, rallies, player_filter, shot_filter, mistake_filter, output_path="mistake_reel.mp4"):
    """Filters rallies by player name, shot type, and mistake type, and exports a training clip."""
    matched = []
    for r in rallies:
        p_ok = (player_filter == "All") or (r["error_player"] == player_filter)
        s_ok = (shot_filter == "All") or (r["error_shot"] == shot_filter) or any(s["shot_type"] == shot_filter for s in r["shots"])
        m_ok = (mistake_filter == "All") or (r["mistake_type"] == mistake_filter)
        if p_ok and s_ok and m_ok:
            matched.append(r)

    if not matched:
        return None, [], "No rallies matched those filters."

    intervals = [(r["clip_start"], r["clip_end"]) for r in matched]
    out_vid = export_clips(video_path, intervals, output_path)
    rows = [
        [
            r["rally_id"],
            f"{r['dead_time']:.2f}s",
            r["error_player"],
            r["error_shot"],
            r["mistake_type"],
            f"{r['clip_start']:.1f}s - {r['clip_end']:.1f}s",
        ]
        for r in matched
    ]
    return out_vid, rows, f"Exported {len(matched)} matching mistake rallies to {output_path}."