# Basketball Shot Analyzer

Detects shot attempts in basketball video and classifies make/miss.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env    # add your Roboflow API key
pytest
```

## Phase 1 — baseline
Put a short clip (~30s) in `videos/`, then:
```bash
python -m shot_analyzer.baseline videos/clip.mp4
```

## Dataset
Pick a basketball detection dataset on Roboflow Universe, then:
```bash
python scripts/download_dataset.py <workspace> <project> <version>
```
