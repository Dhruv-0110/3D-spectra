"""Extract frames from a video for testing depth_inference.py"""
import argparse
import os

import cv2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="e.g. inputs/my_video.mp4")
    p.add_argument("--out-dir", default="runs/demo/frames")
    p.add_argument("--every", type=int, default=15, help="save every Nth frame")
    p.add_argument("--max", type=int, default=12, help="max frames to save")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    os.makedirs(args.out_dir, exist_ok=True)
    i = saved = 0
    while saved < args.max:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            cv2.imwrite(os.path.join(args.out_dir, f"frame_{saved:03d}.jpg"), frame)
            saved += 1
        i += 1
    cap.release()
    print(f"saved {saved} frames to {args.out_dir}")


if __name__ == "__main__":
    main()