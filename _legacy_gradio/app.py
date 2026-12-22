import cv2
import numpy as np
import gradio as gr

from court_geometry import (
    auto_detect_court_corners,
    compute_homography,
    order_corners,
    draw_green_court_overlay,
)
from pickleball_engine import (
    detect_initial_players,
    analyze_match,
    filter_and_export_mistakes,
)

PROC_W = 960


def _bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _render_setup_preview(frame_bgr, corners_px, names_dict, confirmed=False):
    _, H_inv = compute_homography(corners_px)
    players = detect_initial_players(frame_bgr, corners_px, names_dict)
    vis = draw_green_court_overlay(frame_bgr, corners_px, H_inv, players=players, confirmed=confirmed)
    return _bgr_to_rgb(vis)


def on_video_upload(video_path, n_fl, n_fr, n_nl, n_nr):
    if not video_path:
        return None, None, None, False, "Upload a pickleball video to start."

    cap = cv2.VideoCapture(video_path)
    # Grab frame ~0.3s in so players are visible on court
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(fps * 0.3), max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None, None, None, False, "Could not read video file."

    h0, w0 = frame.shape[:2]
    proc_h = int(h0 * PROC_W / w0)
    small = cv2.resize(frame, (PROC_W, proc_h))
    corners = auto_detect_court_corners(small)
    names = {"Far-Left": n_fl, "Far-Right": n_fr, "Near-Left": n_nl, "Near-Right": n_nr}
    preview = _render_setup_preview(small, corners, names, confirmed=False)

    return (
        small,
        corners.tolist(),
        preview,
        False,
        "Auto-detected court lines & 4 players. Tap any corner on the image to fine-tune, type player names, then click 'Confirm Green Court'.",
    )


def on_click_corner(evt: gr.SelectData, frame_bgr, corners_list, n_fl, n_fr, n_nl, n_nr):
    if frame_bgr is None or corners_list is None:
        return corners_list, None, False, "Upload a video first."

    click_pt = np.array([evt.index[0], evt.index[1]], dtype=np.float32)
    corners = np.array(corners_list, dtype=np.float32)

    # Snap the nearest of the 4 corners to the clicked point
    dists = np.linalg.norm(corners - click_pt, axis=1)
    nearest_idx = int(np.argmin(dists))
    corners[nearest_idx] = click_pt
    corners = order_corners(corners)

    names = {"Far-Left": n_fl, "Far-Right": n_fr, "Near-Left": n_nl, "Near-Right": n_nr}
    preview = _render_setup_preview(frame_bgr, corners, names, confirmed=False)
    return corners.tolist(), preview, False, f"Adjusted corner #{nearest_idx + 1}. Confirm green lines match white paint before running."


def on_update_names_or_confirm(confirm_flag, frame_bgr, corners_list, n_fl, n_fr, n_nl, n_nr):
    if frame_bgr is None or corners_list is None:
        return None, False, "Upload a video first."

    corners = np.array(corners_list, dtype=np.float32)
    names = {"Far-Left": n_fl, "Far-Right": n_fr, "Near-Left": n_nl, "Near-Right": n_nr}
    preview = _render_setup_preview(frame_bgr, corners, names, confirmed=confirm_flag)
    msg = (
        "GREEN COURT CONFIRMED! You can now click 'Run 4-Stage AI Analysis'."
        if confirm_flag
        else "Updated player names on preview. Click 'Confirm Green Court' when ready."
    )
    return preview, confirm_flag, msg


def on_run_analysis(
    video_path,
    corners_list,
    confirmed,
    n_fl,
    n_fr,
    n_nl,
    n_nr,
    post_dead,
    pre_serve,
    render_debug,
    progress=gr.Progress(track_tqdm=True),
):
    if not video_path or corners_list is None:
        return None, None, "Please upload a video first.", [], [], None, gr.update(), gr.update(), gr.update()

    if not confirmed:
        return (
            None,
            None,
            "BLOCKED: Please verify the green court lines align with the white paint and click 'Confirm Green Court' first (PB Vision CourtFocus gate).",
            [],
            [],
            None,
            gr.update(),
            gr.update(),
            gr.update(),
        )

    names = {"Far-Left": n_fl, "Far-Right": n_fr, "Near-Left": n_nl, "Near-Right": n_nr}
    res = analyze_match(
        video_path=video_path,
        corners_px=np.array(corners_list, dtype=np.float32),
        player_names_dict=names,
        post_dead_sec=post_dead,
        pre_serve_sec=pre_serve,
        render_debug=render_debug,
        proc_w=PROC_W,
        progress=progress,
    )

    players_found = sorted(list({r["error_player"] for r in res["rallies"]} | {s["player"] for s in res["shots"]}))
    shots_found = sorted(list({r["error_shot"] for r in res["rallies"]} | {s["shot_type"] for s in res["shots"]}))
    mistakes_found = sorted(list({r["mistake_type"] for r in res["rallies"]}))

    return (
        res["trimmed_video"],
        res["debug_video"],
        res["summary"],
        res["rally_rows"],
        res["shot_rows"],
        res,
        gr.update(choices=["All"] + players_found, value="All"),
        gr.update(choices=["All"] + shots_found, value="All"),
        gr.update(choices=["All"] + mistakes_found, value="All"),
    )


def on_export_mistakes(video_path, analysis_res, player_f, shot_f, mistake_f):
    if not video_path or not analysis_res:
        return None, [], "Run match analysis first."
    return filter_and_export_mistakes(
        video_path,
        analysis_res["rallies"],
        player_f,
        shot_f,
        mistake_f,
    )


with gr.Blocks(title="MatchIQ — Pickleball AI Analytics & Mistake Trimmer") as demo:
    gr.Markdown("## MatchIQ — Zero-Audio Pickleball Vision Pipeline (PB Vision Style)")

    state_frame = gr.State(None)
    state_corners = gr.State(None)
    state_confirmed = gr.State(False)
    state_analysis = gr.State(None)

    with gr.Tab("1. Court Setup & Player Names"):
        with gr.Row():
            video_in = gr.Video(label="Upload Pickleball Match Video")
            setup_img = gr.Image(label="Green Court Overlay (Tap image to snap nearest corner)", interactive=False)

        status_box = gr.Textbox(label="CourtFocus Setup Status", interactive=False)

        with gr.Row():
            name_fl = gr.Textbox(label="Far-Left Player Name", value="Far-Left")
            name_fr = gr.Textbox(label="Far-Right Player Name", value="Far-Right")
            name_nl = gr.Textbox(label="Near-Left Player Name", value="Near-Left")
            name_nr = gr.Textbox(label="Near-Right Player Name", value="Near-Right")

        with gr.Row():
            btn_refresh_names = gr.Button("Update Names on Preview")
            btn_confirm_court = gr.Button("Confirm Green Court (Required to Proceed)", variant="primary")

        with gr.Row():
            post_dead_slider = gr.Slider(0.5, 3.0, value=1.5, step=0.25, label="Keep Seconds After Ball Dies (1–2s Recommended)")
            pre_serve_slider = gr.Slider(0.5, 2.5, value=1.0, step=0.25, label="Keep Seconds Before Serve")
            debug_chk = gr.Checkbox(value=True, label="Generate Visual Debug Video (Verify Lines, Names & Ball Trail)")

        btn_run = gr.Button("Run 4-Stage AI Analysis", variant="primary")

    with gr.Tab("2. Trimmed Match & Shot Breakdown"):
        summary_out = gr.Textbox(label="Analysis Summary", lines=4)
        with gr.Row():
            trimmed_vid_out = gr.Video(label="Dead-Time-Removed Highlight Video")
            debug_vid_out = gr.Video(label="Debug Verification Video (Inspect Detection Accuracy)")

        gr.Markdown("### Rally & Mistake Summary")
        rally_table = gr.Dataframe(
            headers=["Rally #", "Start", "Dead Ball", "Clip Cut", "Shots", "Error Player", "Error Shot", "Mistake Type"],
            interactive=False,
        )

        gr.Markdown("### Shot-by-Shot Log")
        shot_table = gr.Dataframe(
            headers=["Rally #", "Shot #", "Time", "Player", "Shot Type", "Zone", "Est. Speed"],
            interactive=False,
        )

    with gr.Tab("3. Mistake Explorer & Training Reel"):
        gr.Markdown("Filter rallies by **Player**, **Shot Type**, and **Mistake Type** to export a targeted drill reel.")
        with gr.Row():
            f_player = gr.Dropdown(choices=["All"], value="All", label="Filter by Player Name")
            f_shot = gr.Dropdown(choices=["All"], value="All", label="Filter by Shot Type")
            f_mistake = gr.Dropdown(choices=["All"], value="All", label="Filter by Mistake Type")

        btn_export_mistake = gr.Button("Export Filtered Mistake Reel", variant="primary")
        mistake_status = gr.Textbox(label="Export Status", interactive=False)
        mistake_vid_out = gr.Video(label="Filtered Mistake Training Video")
        mistake_table = gr.Dataframe(
            headers=["Rally #", "Dead Time", "Error Player", "Error Shot", "Mistake Type", "Clip Window"],
            interactive=False,
        )

    # Wiring
    video_in.change(
        on_video_upload,
        inputs=[video_in, name_fl, name_fr, name_nl, name_nr],
        outputs=[state_frame, state_corners, setup_img, state_confirmed, status_box],
    )
    setup_img.select(
        on_click_corner,
        inputs=[state_frame, state_corners, name_fl, name_fr, name_nl, name_nr],
        outputs=[state_corners, setup_img, state_confirmed, status_box],
    )
    btn_refresh_names.click(
        lambda *args: on_update_names_or_confirm(False, *args),
        inputs=[state_frame, state_corners, name_fl, name_fr, name_nl, name_nr],
        outputs=[setup_img, state_confirmed, status_box],
    )
    btn_confirm_court.click(
        lambda *args: on_update_names_or_confirm(True, *args),
        inputs=[state_frame, state_corners, name_fl, name_fr, name_nl, name_nr],
        outputs=[setup_img, state_confirmed, status_box],
    )
    btn_run.click(
        on_run_analysis,
        inputs=[video_in, state_corners, state_confirmed, name_fl, name_fr, name_nl, name_nr, post_dead_slider, pre_serve_slider, debug_chk],
        outputs=[trimmed_vid_out, debug_vid_out, summary_out, rally_table, shot_table, state_analysis, f_player, f_shot, f_mistake],
    )
    btn_export_mistake.click(
        on_export_mistakes,
        inputs=[video_in, state_analysis, f_player, f_shot, f_mistake],
        outputs=[mistake_vid_out, mistake_table, mistake_status],
    )

demo.launch(server_name="0.0.0.0", server_port=7860)