#!/usr/bin/env python3
"""Export annotated inference frames for false-positive diagnosis.

Joins the recorded qualification debug JPEGs with the detection stream by
header stamp and draws every suv_camo / person_red box.  Used to identify
which scene object the detector mislabels as suv_camo (the 20260812T161148Z
run produced ~500 false-positive detections near person_white and in the
north band).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import rosbag


CLASS_NAMES = {
    6: ("suv_camo", (0, 0, 255)),
    7: ("person_red", (255, 0, 0)),
}
IMAGE_TOPICS = {
    "/team/qualification/uav{}/inference_image/compressed".format(index): "uav{}".format(index)
    for index in range(3)
}
DETECTION_TOPICS = {
    "/team/perception/uav{}/detections".format(index): "uav{}".format(index)
    for index in range(3)
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1,
        help="write only every Nth suv_camo frame (default 1 = all)",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit("output directory already exists; refusing to overwrite")
    args.output_dir.mkdir(parents=True)

    # Load detections first, keyed by (uav, stamp_ns).
    detections = {}
    with rosbag.Bag(str(args.team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(DETECTION_TOPICS)):
            uav = DETECTION_TOPICS[topic]
            stamp = int(message.header.stamp.secs) * 1_000_000_000 + message.header.stamp.nsecs
            rows = []
            for item in message.detections:
                if int(item.class_id) in CLASS_NAMES:
                    rows.append((
                        int(item.class_id),
                        float(item.x1), float(item.y1), float(item.x2), float(item.y2),
                        float(item.confidence),
                    ))
            if rows:
                detections.setdefault((uav, stamp), []).extend(rows)

    written = 0
    suv_seen = 0
    with rosbag.Bag(str(args.team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(IMAGE_TOPICS)):
            uav = IMAGE_TOPICS[topic]
            stamp = int(message.header.stamp.secs) * 1_000_000_000 + message.header.stamp.nsecs
            rows = detections.get((uav, stamp))
            if not rows:
                continue
            suv_rows = [row for row in rows if row[0] == 6]
            if not suv_rows:
                continue
            suv_seen += 1
            if suv_seen % args.sample_every != 0:
                continue
            jpeg = np.frombuffer(bytes(message.data), dtype=np.uint8)
            image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            if image is None:
                continue
            for class_id, x1, y1, x2, y2, confidence in rows:
                name, color = CLASS_NAMES[class_id]
                cv2.rectangle(
                    image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2
                )
                cv2.putText(
                    image,
                    "{} {:.2f}".format(name, confidence),
                    (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
                )
            output = args.output_dir / "{}_{}.png".format(uav, stamp)
            cv2.imwrite(str(output), image)
            written += 1
    report = {
        "schema_version": 1,
        "suv_camo_detection_frames": suv_seen,
        "written_frames": written,
        "output_dir": str(args.output_dir),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
