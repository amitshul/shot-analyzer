"""Download a Roboflow Universe dataset in YOLO format into data/.

Usage:
    python scripts/download_dataset.py <workspace> <project> <version>

Take workspace/project/version from the dataset URL:
    https://universe.roboflow.com/<workspace>/<project>/dataset/<version>
"""
import os
import sys

from dotenv import load_dotenv
from roboflow import Roboflow


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    workspace, project, version = sys.argv[1], sys.argv[2], int(sys.argv[3])

    load_dotenv()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("ROBOFLOW_API_KEY missing - copy .env.example to .env and fill it in")

    rf = Roboflow(api_key=api_key)
    dataset = rf.workspace(workspace).project(project).version(version).download(
        model_format="yolov8",  # standard YOLO txt format, works with YOLO26 too
        location=f"data/{project}-v{version}",
    )
    print(f"Downloaded to {dataset.location}")


if __name__ == "__main__":
    main()
