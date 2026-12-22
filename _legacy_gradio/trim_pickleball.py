import cv2
import numpy as np
import subprocess
import os
import wave
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

def detect_paddle_hits(video_path, sensitivity=8.5, min_hit_spacing=0.25):
    """Extract audio and detect sharp paddle-hit timestamps."""
    temp_wav = "temp_audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", temp_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not os.path.exists(temp_wav):
        print("Warning: No audio track found.")
        return []

    with wave.open(temp_wav, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    os.remove(temp_wav)

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if len(audio) < sr:
        return []

    sharpness = np.abs(np.diff(audio))
    win_size = int(sr * 0.02)
    num_windows = len(sharpness) // win_size
    peaks = sharpness[:num_windows * win_size].reshape(num_windows, win_size).max(axis=1)

    median = np.median(peaks)
    mad = np.median(np.abs(peaks - median)) + 1e-6
    threshold = max(median + sensitivity * mad, np.percentile(peaks, 99.5) * 0.22)

    hit_indices = np.where(peaks > threshold)[0]
    hits = []
    for idx in hit_indices:
        t = idx * 0.02
        if not hits or (t - hits[-1]) >= min_hit_spacing:
            hits.append(t)

    return hits

def find_active_rallies(
    video_path,
    sample_fps=3,
    pre_serve_pad=0.8,
    post_point_pad=1.5,
    max_hit_gap=4.0,
    min_hits=2
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open {video_path}.")
        return []

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / orig_fps
    frame_step = max(1, int(round(orig_fps / sample_fps)))

    print("Step 1/2: Detecting paddle hits from audio...")
    hits = detect_paddle_hits(video_path)
    print(f"Found {len(hits)} sharp audio hits.")

    print(f"Step 2/2: Scanning {duration:.1f}s video ({orig_fps:.1f} FPS)...")
    active_timestamps = []
    prev_centers = []
    last_printed_pct = -10

    for frame_idx in range(total_frames):
        # Fast sequential skip (avoids slow keyframe seeking)
        if frame_idx % frame_step != 0:
            if not cap.grab():
                break
            continue

        ret, frame = cap.read()
        if not ret:
            break

        pct = int((frame_idx / total_frames) * 100)
        if pct >= last_printed_pct + 10:
            print(f"Scanning video: {pct}% ({frame_idx / orig_fps:.0f}s / {duration:.0f}s)")
            last_printed_pct = pct

        timestamp = frame_idx / orig_fps
        small_frame = cv2.resize(frame, (640, 360))
        results = model(small_frame, classes=[0], verbose=False)

        curr_centers = []
        for box in results[0].boxes.xyxy:
            x1, y1, x2, y2 = box.tolist()
            if (y2 - y1) > 65:
                curr_centers.append(((x1 + x2) / 2, (y1 + y2) / 2))

        movement = 0
        if len(curr_centers) >= 2 and len(prev_centers) >= 2:
            for c in curr_centers:
                min_dist = min(((c[0] - p[0])**2 + (c[1] - p[1])**2)**0.5 for p in prev_centers)
                movement += min_dist

        if movement > 18:
            active_timestamps.append(timestamp)

        prev_centers = curr_centers

    cap.release()
    print("Scanning video: 100% complete.")

    raw_rallies = []
    if hits:
        cluster = [hits[0]]
        for h in hits[1:]:
            if (h - cluster[-1]) <= max_hit_gap:
                cluster.append(h)
            else:
                if len(cluster) >= min_hits:
                    raw_rallies.append((cluster[0], cluster[-1]))
                cluster = [h]
        if len(cluster) >= min_hits:
            raw_rallies.append((cluster[0], cluster[-1]))

        confirmed_rallies = []
        for first_hit, last_hit in raw_rallies:
            has_motion = any((first_hit - 1.0) <= t <= (last_hit + 1.0) for t in active_timestamps)
            if has_motion:
                start = max(0.0, first_hit - pre_serve_pad)
                end = min(duration, last_hit + post_point_pad)
                confirmed_rallies.append((start, end))
    else:
        confirmed_rallies = []

    merged = []
    for start, end in sorted(confirmed_rallies):
        if merged and start <= merged[-1][1] + 0.5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    return merged

def export_trimmed_video(video_path, rallies, output_path="trimmed_match.mp4"):
    if not rallies:
        print("No rallies detected! Try lowering sensitivity from 8.5 to 6.0.")
        return

    total = len(rallies)
    print(f"Found {total} rallies. Exporting frame-accurate clips...")
    clip_files = []

    for i, (start, end) in enumerate(rallies, start=1):
        clip_duration = max(0.5, end - start)
        print(f"Cutting rally {i}/{total} ({start:.1f}s - {end:.1f}s)...")
        clip_name = f"temp_clip_{i}.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start:.3f}",
            "-i", video_path,
            "-t", f"{clip_duration:.3f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            clip_name
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clip_files.append(clip_name)

    print("Merging all rallies into final video...")
    with open("concat_list.txt", "w") as f:
        for clip in clip_files:
            f.write(f"file '{clip}'\n")

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", "concat_list.txt", "-c", "copy", output_path
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for clip in clip_files:
        if os.path.exists(clip):
            os.remove(clip)
    if os.path.exists("concat_list.txt"):
        os.remove("concat_list.txt")

    print(f"Done! Saved highlight video to: {output_path}")

if __name__ == "__main__":
    print("Starting Pickleball AI...")
    rallies = find_active_rallies("match.mp4")
    export_trimmed_video("match.mp4", rallies)