"""CLI script to run the ingestion pipeline on a directory of videos."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vcmr.ingestion.pipeline import IngestionPipeline


def main():
    parser = argparse.ArgumentParser(description="Ingest videos into VCMR")
    parser.add_argument("input", type=str, help="Video file or directory")
    parser.add_argument("--video-id", type=str, default=None, help="Override video ID")
    args = parser.parse_args()

    pipeline = IngestionPipeline()
    input_path = Path(args.input)

    if input_path.is_dir():
        pipeline.ingest_directory(input_path)
    elif input_path.is_file():
        pipeline.ingest_video(input_path, video_id=args.video_id)
    else:
        print(f"Error: {input_path} not found")
        sys.exit(1)


if __name__ == "__main__":
    main()
