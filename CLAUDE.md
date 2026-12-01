# Basketball Shot Analyzer

Input: basketball video (game or practice). Output: detected shot attempts,
make/miss per shot, stats, and later a shot chart.

## Layout
- `src/shot_analyzer/` — package code
- `scripts/` — one-off utilities (dataset download)
- `tests/` — pytest, run with `pytest`
- `data/` — datasets (gitignored, downloaded via Roboflow API)
- `videos/` — input clips (gitignored)
- `runs/` — Ultralytics outputs (gitignored)

## Stack
Python 3.10+, Ultralytics YOLO26, Roboflow SDK, pytest. API key in `.env`.

## Phases (one session per phase; each must pass its check before moving on)
1. **Baseline** — pretrained `yolo26n.pt` on a clip.
   Check: annotated video saved; ball/person detection rates recorded in `NOTES.md`.
2. **Fine-tune** — train on Roboflow basketball dataset (ball, hoop, player).
   Check: val mAP50 for `ball` clearly above baseline; numbers in `NOTES.md`.
3. **Tracking** — ByteTrack for players; interpolate/Kalman for ball gaps.
   Check: % frames with a ball position, before vs after gap filling.
4. **Shot detection** — ball above rim then below inside rim box = make.
   Ground truth (~50 hand-labeled shots) and eval script come BEFORE the logic.
   Check: precision/recall of attempts, make/miss accuracy vs GT.
5. **Shot chart** (optional) — court homography.
6. **Demo** — Gradio app + README with metrics.

Current phase: 1

## Rules
- State assumptions; if ambiguous, ask instead of guessing.
- Minimum code that solves the current phase. No speculative abstractions.
- Surgical changes only; match existing style.
- Every phase ends with a measurable check. Record results and decisions in `NOTES.md`.
