"""Phase 1 baseline: run a COCO-pretrained YOLO on a video.

Saves an annotated video under runs/ and prints, per class of interest,
the fraction of frames where it was detected. That number is the
baseline that phase 2 (fine-tuning) has to beat.

Usage:
    python -m shot_analyzer.baseline videos/clip.mp4
"""
import sys

COCO_CLASSES = {"person": 0, "sports ball": 32}


def detection_rate(frames: list[set[int]], class_id: int) -> float:
    """Fraction of frames in which class_id was detected at least once."""
    if not frames:
        return 0.0
    return sum(class_id in f for f in frames) / len(frames)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")  # downloads weights on first run
    frames = []
    for result in model.predict(sys.argv[1], stream=True, save=True, conf=0.25):
        frames.append({int(c) for c in result.boxes.cls.tolist()})

    print(f"Frames: {len(frames)}")
    for name, cid in COCO_CLASSES.items():
        print(f"{name:12s} detected in {detection_rate(frames, cid):.1%} of frames")


if __name__ == "__main__":
    main()
