# PickleballIQ / MatchIQ

**Work in progress. This is not a successful or finished project.**

This version still **cannot reliably recognize a pickleball serve**, and it still **cannot reliably recognize the end of a rally** (ball into the net, ball out, or ball in and dead). Trimmed videos can start in the middle of a point, jump during play, or keep walking and ball pickup after the point is over.

Please treat every automatic cut, score, and highlight as experimental.

The active code lives on the [`work-in-progress`](https://github.com/jackylmc/PickleballIQ/tree/work-in-progress) branch. `main` only points here so unfinished detection is not mistaken for a release.

## What this project is trying to do

PickleballIQ (app name MatchIQ) is a local phone-and-PC tool for recreational pickleball:

1. Upload a match video.
2. Split the match into rallies, from serve to ball dead.
3. Keep a trimmed video of only the points.
4. Review players, mistakes, and export reels.

The phone UI, upload flow, local database, FFmpeg trimming, and export reels are in place. The unsolved core is rally understanding: **when the serve starts**, and **when the point actually ends**.

## Current status

| Area | Status |
| --- | --- |
| Phone PWA, library, match review, PIN lock | Working prototype |
| Video upload, storage, FFmpeg trim/export | Working prototype |
| Player slot crops with YOLO person detection | Partial |
| Serve start detection | **Not reliable** |
| Rally end detection (net / out / in and dead) | **Not reliable** |
| Same cuts on sideline and behind-baseline camera angles | **Not reliable** |
| Shot-by-shot scoring without manual correction | **Not reliable** |

A detector tuned on one camera angle has broken on another. Sideline footage and behind-baseline footage change ball size, speed, bounce direction, and background clutter. Color and motion heuristics are not enough.

Optional Gemini analysis exists in the code, but it is not a finished solution either. The local OpenCV path is the default when no API key is set.

## What collaborators can help with

The most useful work is a rally model that holds up on real recreational footage:

- Detect the serve as the start of a point, including short serves and late camera starts.
- Detect the true end: net, out, winner that bounces twice, or a dead ball that is not chased yet.
- Ignore walking, celebrations, and picking the ball up.
- Handle both sideline and behind-baseline cameras.
- Keep neighboring courts and spare balls from creating fake rallies.
- Evaluate against labeled timestamps, not only one sample video.

Possible directions include a dedicated pickleball ball model, TrackNet-style tracking, court homography, audio impact cues, and a small labeled dataset. Ideas and failed experiments are welcome if they are measured against full points.

If you want to help, open a GitHub Discussion or Issue on this repo. Please say what camera angles you can test.

## What is not in this public repo

To keep personal footage and secrets offline, GitHub does **not** include:

- Match videos
- The local SQLite library
- `.env` API keys
- YOLO weight files (`yolo11n.pt` downloads on first use)
- Local scratch frames and one-off debug scripts

Use your own match video when testing.

## Run the prototype

You need Python 3.11+, Node.js 18+, and FFmpeg (`ffmpeg` and `ffprobe` on `PATH`).

```bat
cd PickleballIQ
python -m pip install -r backend/requirements.txt
copy .env.example .env
cd frontend
npm install
npm run build
cd ..
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

On Windows you can also run `start_matchiq.bat` after the frontend is built.

A Gemini API key is optional. Put it in `.env` only if you want to try the cloud analyzer:

```
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.8-flash
```

## Project layout

```
backend/           FastAPI app, SQLite, OpenCV rally scan, FFmpeg helpers
frontend/          React + TypeScript + Vite phone UI
tests/             Pipeline tests
_legacy_gradio/    Earlier Gradio experiment
```

## Tests

```bat
python -m pytest tests
```

These tests check the app pipeline. They do **not** prove that serve and rally-end detection works on real matches.

## License

MIT. See [LICENSE](LICENSE).
