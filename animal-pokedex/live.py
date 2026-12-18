"""
Live Pokédex: point your webcam at an animal and hear it identified.

Usage:
    python live.py                 # default webcam (index 0)
    python live.py --camera 1      # external webcam

Controls in the window:
    q  — quit
    r  — reset cooldown (re-scan same animal immediately)
"""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Live Animal Pokédex")
    parser.add_argument(
        "--camera", type=int, default=0,
        help="OpenCV camera index (default: 0 = built-in webcam)",
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help=(
            "Override camera with a video file, RTSP URL, or device path. "
            "Examples: --source inputs/dog_video.mp4  --source rtsp://192.168.1.x/stream"
        ),
    )
    args = parser.parse_args()

    print("⏳ Loading libraries...", flush=True, end=" ")
    from src.live_pipeline import LivePokedexPipeline
    print("done.\n")

    pipeline = LivePokedexPipeline()

    # --source overrides --camera; source can be a file path, RTSP URL, or int index
    source = args.source if args.source is not None else args.camera
    pipeline.run(camera_source=source)


if __name__ == "__main__":
    main()
