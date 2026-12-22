import cv2
import numpy as np

# Standard pickleball court dimensions in feet
COURT_W_FT = 20.0
COURT_L_FT = 44.0
FAR_NVZ_Y_FT = 15.0
NET_Y_FT = 22.0
NEAR_NVZ_Y_FT = 29.0
CENTER_X_FT = 10.0

COURT_CORNERS_FT = np.array(
    [
        [0.0, 0.0],               # Top-Left (Far-Left)
        [COURT_W_FT, 0.0],        # Top-Right (Far-Right)
        [COURT_W_FT, COURT_L_FT], # Bottom-Right (Near-Right)
        [0.0, COURT_L_FT],        # Bottom-Left (Near-Left)
    ],
    dtype=np.float32,
)


def order_corners(pts):
    """Orders 4 corner points consistently as [Far-Left, Far-Right, Near-Right, Near-Left]."""
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    # Split into top 2 (smaller y) and bottom 2 (larger y)
    by_y = pts[np.argsort(pts[:, 1])]
    top = by_y[:2]
    bottom = by_y[2:]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def auto_detect_court_corners(frame_bgr):
    """
    Scans frame 1 for painted court surface + white court lines to propose the 4 outer corners.
    Falls back to a sensible centered trapezoid if court colors are non-standard.
    """
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # 1. Detect blue/teal/green painted court surfaces in lower 72% of frame
    # Works strongly on blue courts with grey kitchen and green walls
    blue_mask = cv2.inRange(hsv, np.array([88, 35, 45]), np.array([135, 255, 255]))
    white_mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 65, 255]))

    # Ignore ceiling lights / top wall
    blue_mask[: int(h * 0.30), :] = 0
    white_mask[: int(h * 0.30), :] = 0

    # Combine painted playing surface + interior lines to isolate the main court
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    court_blob = cv2.morphologyEx(cv2.bitwise_or(blue_mask, cv2.bitwise_and(white_mask, cv2.dilate(blue_mask, kernel_close))), cv2.MORPH_CLOSE, kernel_close)

    # Pick the largest contour closest to the horizontal center (ignores adjacent side courts)
    contours, _ = cv2.findContours(court_blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (w * h * 0.08):
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        center_penalty = abs(cx - w * 0.5) / (w * 0.5)
        score = area * max(0.2, 1.0 - center_penalty)
        if score > best_score:
            best_score = score
            best_cnt = cnt

    if best_cnt is not None:
        hull = cv2.convexHull(best_cnt)
        peri = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.03 * peri, True)

        if len(approx) == 4:
            return order_corners(approx.reshape(4, 2))

        # Project hull points to find extreme 4 trapezoid corners
        pts = hull.reshape(-1, 2).astype(np.float32)
        min_y, max_y = np.min(pts[:, 1]), np.max(pts[:, 1])
        top_band = pts[pts[:, 1] <= min_y + (max_y - min_y) * 0.15]
        bot_band = pts[pts[:, 1] >= max_y - (max_y - min_y) * 0.15]

        if len(top_band) >= 2 and len(bot_band) >= 2:
            tl = top_band[np.argmin(top_band[:, 0])]
            tr = top_band[np.argmax(top_band[:, 0])]
            bl = bot_band[np.argmin(bot_band[:, 0])]
            br = bot_band[np.argmax(bot_band[:, 0])]
            return order_corners([tl, tr, br, bl])

    # Clean fallback trapezoid if court color differs completely
    return order_corners(
        [
            [w * 0.35, h * 0.42],
            [w * 0.68, h * 0.42],
            [w * 0.92, h * 0.96],
            [w * 0.08, h * 0.96],
        ]
    )


def compute_homography(corners_px):
    """Returns (H: pixel -> court_ft, H_inv: court_ft -> pixel)."""
    ordered = order_corners(corners_px)
    H = cv2.getPerspectiveTransform(ordered, COURT_CORNERS_FT)
    H_inv = cv2.getPerspectiveTransform(COURT_CORNERS_FT, ordered)
    return H, H_inv


def pixel_to_court(pt_px, H):
    arr = np.array([[[float(pt_px[0]), float(pt_px[1])]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(arr, H)[0][0]
    return float(mapped[0]), float(mapped[1])


def court_to_pixel(pt_ft, H_inv):
    arr = np.array([[[float(pt_ft[0]), float(pt_ft[1])]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(arr, H_inv)[0][0]
    return int(round(mapped[0])), int(round(mapped[1]))


def build_court_airspace_mask(width, height, H_inv):
    """
    Creates a strict mask covering your 20x44 ft court + overhead ball airspace
    while cutting off neighboring courts on the left and right.
    """
    mask = np.zeros((height, width), dtype=np.uint8)

    # Outer floor corners with slight 2.5 ft sideline margin for wide shots/ATP
    fl = court_to_pixel((-2.5, -2.0), H_inv)
    fr = court_to_pixel((COURT_W_FT + 2.5, -2.0), H_inv)
    br = court_to_pixel((COURT_W_FT + 3.0, COURT_L_FT + 5.0), H_inv)
    bl = court_to_pixel((-3.0, COURT_L_FT + 5.0), H_inv)

    # Extend straight up from far corners to capture lobs & high serves without widening into adjacent courts
    sky_fl = (max(0, min(width - 1, fl[0])), max(0, int(height * 0.03)))
    sky_fr = (max(0, min(width - 1, fr[0])), max(0, int(height * 0.03)))

    poly = np.array(
        [
            sky_fl,
            sky_fr,
            (min(width - 1, max(0, br[0])), min(height - 1, max(0, br[1]))),
            (min(width - 1, max(0, bl[0])), min(height - 1, max(0, bl[1]))),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [poly], 255)
    return mask, poly


def draw_green_court_overlay(frame_bgr, corners_px, H_inv, players=None, confirmed=False):
    """
    Draws a PB Vision-style green alignment overlay:
    outer sidelines, baselines, 7-ft kitchen lines, center service lines, and net line.
    """
    out = frame_bgr.copy()
    line_color = (0, 255, 0) if confirmed else (0, 220, 255)  # Bright Green when confirmed, Yellow-Green during setup
    fill_color = (0, 200, 0) if confirmed else (0, 180, 220)

    # Semi-transparent green court tint
    overlay = out.copy()
    outer_pts = np.array(
        [
            court_to_pixel((0, 0), H_inv),
            court_to_pixel((COURT_W_FT, 0), H_inv),
            court_to_pixel((COURT_W_FT, COURT_L_FT), H_inv),
            court_to_pixel((0, COURT_L_FT), H_inv),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(overlay, [outer_pts], fill_color)
    cv2.addWeighted(overlay, 0.14, out, 0.86, 0, out)

    # All standard pickleball court lines mapped from exact feet -> pixels
    lines_ft = [
        ((0, 0), (COURT_W_FT, 0)),                     # Far Baseline
        ((0, COURT_L_FT), (COURT_W_FT, COURT_L_FT)),   # Near Baseline
        ((0, 0), (0, COURT_L_FT)),                     # Left Sideline
        ((COURT_W_FT, 0), (COURT_W_FT, COURT_L_FT)),   # Right Sideline
        ((0, FAR_NVZ_Y_FT), (COURT_W_FT, FAR_NVZ_Y_FT)),     # Far Kitchen Line
        ((0, NEAR_NVZ_Y_FT), (COURT_W_FT, NEAR_NVZ_Y_FT)),   # Near Kitchen Line
        ((CENTER_X_FT, 0), (CENTER_X_FT, FAR_NVZ_Y_FT)),     # Far Center Line
        ((CENTER_X_FT, NEAR_NVZ_Y_FT), (CENTER_X_FT, COURT_L_FT)),  # Near Center Line
    ]
    for p1, p2 in lines_ft:
        cv2.line(out, court_to_pixel(p1, H_inv), court_to_pixel(p2, H_inv), line_color, 2, cv2.LINE_AA)

    # Net line (distinct cyan/green highlight)
    cv2.line(
        out,
        court_to_pixel((0, NET_Y_FT), H_inv),
        court_to_pixel((COURT_W_FT, NET_Y_FT), H_inv),
        (0, 255, 140),
        3,
        cv2.LINE_AA,
    )

    # Corner markers
    labels = ["1:FL", "2:FR", "3:NR", "4:NL"]
    for idx, pt in enumerate(order_corners(corners_px)):
        cx, cy = int(pt[0]), int(pt[1])
        cv2.circle(out, (cx, cy), 8, (0, 255, 0), -1)
        cv2.circle(out, (cx, cy), 9, (0, 0, 0), 2)
        cv2.putText(out, labels[idx], (cx + 10, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # Draw detected players with slot labels so user can type exact names
    if players:
        slot_colors = {
            "Far-Left": (0, 165, 255),
            "Far-Right": (255, 140, 0),
            "Near-Left": (255, 255, 0),
            "Near-Right": (255, 80, 255),
        }
        for p in players:
            x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
            col = slot_colors.get(p["slot"], (0, 255, 0))
            name_label = p.get("name", p["slot"])
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            cv2.rectangle(out, (x1, max(0, y1 - 24)), (x1 + len(name_label) * 10 + 12, y1), col, -1)
            cv2.putText(out, name_label, (x1 + 5, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    banner = "COURT LOCKED (GREEN) - READY TO ANALYZE" if confirmed else "ALIGN GREEN LINES TO WHITE PAINT -> CLICK TO ADJUST CORNERS"
    cv2.rectangle(out, (0, 0), (out.shape[1], 32), (0, 140, 0) if confirmed else (30, 30, 30), -1)
    cv2.putText(out, banner, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out