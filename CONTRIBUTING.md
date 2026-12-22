# Contributing

This repository is a **work in progress**. The current detector still cannot reliably find pickleball serves or rally endings. Please do not describe a change as solving the product unless it is measured on full points from serve to ball dead.

## Ground rules

- Keep `main` as a pointer. Day-to-day work goes to `work-in-progress` or a branch from it.
- Do not commit match videos, API keys, `.env`, databases, or model weights.
- Do not upload other people's footage unless you have permission to share it.
- Prefer a failing example with timestamps over a vague "it still cuts early" note.

## Useful first contributions

1. A labeled test set: serve start and ball-dead time for each point, plus camera angle.
2. A ball tracker that survives blur, occlusion, and both sideline and baseline views.
3. An end-of-rally rule for net, out, and in-play balls that die without a second bounce being obvious.
4. A report showing false starts, missed serves, mid-rally cuts, and leftover walking.

## Local setup

Follow the run steps in [README.md](README.md). Open an Issue or Discussion before a large rewrite so two people do not rebuild the same detector in parallel.
