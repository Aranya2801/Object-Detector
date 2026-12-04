"""Run the detector on an image, a folder, a video file, a webcam or an RTSP url.

Examples
    python detect.py --source street.jpg
    python detect.py --source traffic.mp4 --track --line 0,400,1280,400 --save out.mp4
    python detect.py --source 0 --restore            # webcam, with restoration
    python detect.py --source night.mp4 --restore --show-restored
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from objdet.counter import LineCounter
from objdet.restore import restore

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image / folder / video / webcam index / rtsp url")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--classes", nargs="*", default=None, help="class names to keep, e.g. person car")
    ap.add_argument("--track", action="store_true", help="ByteTrack ids across frames")
    ap.add_argument("--line", default=None, help="x1,y1,x2,y2 counting line (needs --track)")
    ap.add_argument("--restore", action="store_true", help="denoise/dehaze before detection")
    ap.add_argument("--show-restored", action="store_true", help="draw on the restored frame")
    ap.add_argument("--save", default=None, help="output image/video path")
    ap.add_argument("--no-view", action="store_true")
    return ap.parse_args()


def draw(frame, boxes, names, cls, conf, ids=None):
    for i, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
        c = int(cls[i])
        color = tuple(int(v) for v in np.random.default_rng(c).integers(60, 255, 3))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{names[c]} {conf[i]:.2f}" + (f" #{int(ids[i])}" if ids is not None else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def main():
    args = parse_args()
    from ultralytics import YOLO

    model = YOLO(args.weights)
    names = model.names
    keep = None
    if args.classes:
        lookup = {v: k for k, v in names.items()}
        missing = [c for c in args.classes if c not in lookup]
        if missing:
            raise SystemExit(f"unknown classes: {missing}")
        keep = [lookup[c] for c in args.classes]

    counter = None
    if args.line:
        if not args.track:
            raise SystemExit("--line needs --track")
        x1, y1, x2, y2 = map(int, args.line.split(","))
        counter = LineCounter((x1, y1), (x2, y2))

    src = args.source
    path = Path(src)
    if path.is_dir() or path.suffix.lower() in IMG_EXT:
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT) if path.is_dir() else [path]
        for f in files:
            frame = cv2.imread(str(f))
            if args.restore:
                fixed, log = restore(frame)
                print(f"{f.name}: restore {log.applied or 'nothing'} ({log.ms:.0f} ms)")
                frame_in = fixed
                if args.show_restored:
                    frame = fixed
            else:
                frame_in = frame
            r = model.predict(frame_in, conf=args.conf, imgsz=args.imgsz, classes=keep, verbose=False)[0]
            b = r.boxes
            out = draw(frame.copy(), b.xyxy.cpu().numpy(), names, b.cls.cpu().numpy(), b.conf.cpu().numpy())
            print(f"{f.name}: {len(b)} objects")
            if args.save:
                dst = Path(args.save)
                if len(files) > 1:
                    dst.mkdir(parents=True, exist_ok=True)
                    dst = dst / f.name
                cv2.imwrite(str(dst), out)
            if not args.no_view:
                cv2.imshow("detect", out)
                cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"could not open {src}")
    writer = None
    fps_avg = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        frame_in = frame
        if args.restore:
            frame_in, _ = restore(frame)
            if args.show_restored:
                frame = frame_in
        if args.track:
            r = model.track(frame_in, conf=args.conf, imgsz=args.imgsz, classes=keep,
                            persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        else:
            r = model.predict(frame_in, conf=args.conf, imgsz=args.imgsz, classes=keep, verbose=False)[0]
        b = r.boxes
        boxes = b.xyxy.cpu().numpy()
        ids = b.id.cpu().numpy() if (args.track and b.id is not None) else None
        out = draw(frame.copy(), boxes, names, b.cls.cpu().numpy(), b.conf.cpu().numpy(), ids)

        if counter is not None and ids is not None:
            counter.update(ids, boxes)
        if counter is not None:
            cv2.line(out, counter.a, counter.b, (0, 0, 255), 2)
            cv2.putText(out, f"in {counter.n_in}  out {counter.n_out}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        fps_avg = fps if fps_avg is None else 0.9 * fps_avg + 0.1 * fps
        cv2.putText(out, f"{fps_avg:.1f} fps", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if args.save:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
            writer.write(out)
        if not args.no_view:
            cv2.imshow("detect", out)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
