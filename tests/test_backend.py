"""Backend verification tests for CONFINEGUARD AI."""

from __future__ import annotations

import cv2
import numpy as np

from backend.detector import PersonTrackingSession, YoloPersonEngine, decode_jpeg_bytes
from backend.line_counter import LineConfig, VirtualLineCounter
from backend.tracker import WalkingPersonTracker


def _box(track_id, x1, y1, x2, y2, conf=0.9, hits=3):
    return {"track_id": track_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": conf, "hits": hits}


def test_virtual_line_crossing_vertical():
    counter = VirtualLineCounter(LineConfig(orientation="vertical", position=0.5, invert_direction=False))
    # Person #1 starts fully on left (outside)
    counter.update([_box(1, 100, 100, 180, 300)], 640, 480)
    assert counter.total_entered == 0
    assert counter.total_exited == 0
    assert counter.currently_inside == 0

    # Fully-right frames are candidates until CONFIRM_FRAMES consecutive clears
    assert counter.update([_box(1, 400, 100, 480, 300, 0.92)], 640, 480) == []
    assert counter.update([_box(1, 405, 100, 485, 300, 0.92)], 640, 480) == []
    assert counter.total_entered == 0

    events_in = counter.update([_box(1, 410, 100, 490, 300, 0.92)], 640, 480)
    assert len(events_in) == 1
    assert events_in[0]["event_type"] == "ENTER"
    assert counter.total_entered == 1
    assert counter.currently_inside == 1

    counter._tracks[1].last_cross_at -= 1.0
    assert counter.update([_box(1, 80, 100, 160, 300, 0.88)], 640, 480) == []
    assert counter.update([_box(1, 75, 100, 155, 300, 0.88)], 640, 480) == []
    events_out = counter.update([_box(1, 70, 100, 150, 300, 0.88)], 640, 480)
    assert len(events_out) == 1
    assert events_out[0]["event_type"] == "EXIT"
    assert counter.total_entered == 1
    assert counter.total_exited == 1
    assert counter.currently_inside == 0


def test_abort_in_middle_of_entry_is_not_counted():
    counter = VirtualLineCounter(LineConfig(orientation="vertical", position=0.5, invert_direction=False))
    counter.update([_box(3, 80, 90, 170, 310)], 640, 480)
    # Body overlaps the center line (x=320) — in transit
    counter.update([_box(3, 270, 90, 370, 310)], 640, 480)
    counter.update([_box(3, 280, 90, 380, 310)], 640, 480)
    # Turns back fully to the outside
    counter.update([_box(3, 70, 90, 160, 310)], 640, 480)
    counter.update([_box(3, 60, 90, 150, 310)], 640, 480)
    assert counter.total_entered == 0
    assert counter.total_exited == 0
    assert counter.currently_inside == 0

    # Almost completes (2 fully-inside frames) then turns back — still not counted
    counter.update([_box(3, 400, 90, 490, 310)], 640, 480)
    counter.update([_box(3, 410, 90, 500, 310)], 640, 480)
    counter.update([_box(3, 70, 90, 160, 310)], 640, 480)
    counter.update([_box(3, 60, 90, 150, 310)], 640, 480)
    assert counter.total_entered == 0


def test_counts_only_after_full_body_clears():
    counter = VirtualLineCounter(LineConfig(orientation="vertical", position=0.5, invert_direction=False))
    counter.update([_box(4, 80, 90, 170, 310)], 640, 480)
    # Straddle: hip may be past the line but the body is not fully inside
    counter.update([_box(4, 250, 90, 360, 310)], 640, 480)
    assert counter.total_entered == 0
    counter.update([_box(4, 400, 90, 490, 310)], 640, 480)
    counter.update([_box(4, 405, 90, 495, 310)], 640, 480)
    assert counter.total_entered == 0
    ev = counter.update([_box(4, 410, 90, 500, 310)], 640, 480)
    assert len(ev) == 1
    assert ev[0]["event_type"] == "ENTER"
    assert counter.currently_inside == 1


def test_virtual_line_crossing_horizontal_inverted():
    counter = VirtualLineCounter(LineConfig(orientation="horizontal", position=0.5, invert_direction=True))
    # Bottom -> Top = ENTER when inverted
    counter.update([_box(7, 200, 320, 280, 440)], 640, 480)
    counter.update([_box(7, 200, 40, 280, 160)], 640, 480)
    counter.update([_box(7, 200, 35, 280, 155)], 640, 480)
    ev = counter.update([_box(7, 200, 30, 280, 150)], 640, 480)
    assert len(ev) == 1
    assert ev[0]["event_type"] == "ENTER"
    assert counter.currently_inside == 1


def test_walking_from_deadband_and_trail():
    counter = VirtualLineCounter(LineConfig(orientation="vertical", position=0.5, invert_direction=False))
    dets1 = [_box(12, 80, 100, 170, 320, 0.45)]
    ev1 = counter.update(dets1, 640, 480)
    assert len(ev1) == 0
    assert len(dets1[0]["trail"]) == 1

    # Overlaps the line — still not an entry
    dets_mid = [_box(12, 290, 100, 360, 320, 0.50)]
    ev_mid = counter.update(dets_mid, 640, 480)
    assert len(ev_mid) == 0
    assert dets_mid[0]["zone"] == "CROSSING"

    dets2 = [_box(12, 400, 100, 490, 320, 0.52)]
    counter.update(dets2, 640, 480)
    counter.update([_box(12, 405, 100, 495, 320, 0.53)], 640, 480)
    dets3 = [_box(12, 410, 100, 500, 320, 0.55)]
    ev3 = counter.update(dets3, 640, 480)
    assert len(ev3) == 1
    assert ev3[0]["event_type"] == "ENTER"
    assert counter.total_entered == 1
    assert len(dets3[0]["trail"]) >= 2


def test_yolo_tracking_session():
    engine = YoloPersonEngine()
    session = PersonTrackingSession(engine)

    img = np.zeros((360, 640, 3), dtype=np.uint8)
    ok, jpg = cv2.imencode(".jpg", img)
    assert ok

    frame = decode_jpeg_bytes(jpg.tobytes())
    assert frame is not None

    res = session.process_frame(frame)
    assert res["frame_width"] == 640
    assert res["frame_height"] == 360
    assert isinstance(res["boxes"], list)
    assert res["stats"]["currently_inside"] == 0

    session.update_settings({"conf_threshold": 0.45, "orientation": "horizontal", "position": 0.6})
    res2 = session.process_frame(frame)
    assert res2["stats"]["line"]["orientation"] == "horizontal"


def test_walking_tracker_and_crossing_under_fast_walk():
    tracker = WalkingPersonTracker(high_conf_thresh=0.30, low_conf_thresh=0.14)
    counter = VirtualLineCounter(LineConfig(orientation="vertical", position=0.5, invert_direction=False))

    assert tracker.update(np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)) == []

    steps = [
        (100, 0.40),
        (145, 0.40),
        (190, 0.22),
        (240, 0.38),
        (295, 0.41),
        (355, 0.40),
        (415, 0.39),
        (470, 0.41),
        (520, 0.42),
        (560, 0.42),
    ]
    seen_ids = set()
    for cx, conf in steps:
        xyxy = np.array([[cx - 35, 100, cx + 35, 300]], dtype=np.float32)
        confs = np.array([conf], dtype=np.float32)
        tracked = tracker.update(xyxy, confs)
        assert len(tracked) == 1, f"Lost walking person at cx={cx}, conf={conf}"
        seen_ids.add(tracked[0]["track_id"])
        counter.update(tracked, 640, 480)

    assert len(seen_ids) == 1, f"Track ID changed during walk: {seen_ids}"
    assert counter.total_entered == 1
    assert counter.total_exited == 0
    assert counter.currently_inside == 1


def test_no_overcount_on_duplicate_boxes_or_fast_split():
    tracker = WalkingPersonTracker(high_conf_thresh=0.30, low_conf_thresh=0.16)
    counter = VirtualLineCounter(LineConfig(orientation="vertical", position=0.5, invert_direction=False))

    frames = [
        (np.array([[100, 100, 180, 300]], dtype=np.float32), np.array([0.80], dtype=np.float32)),
        (np.array([[180, 100, 260, 300]], dtype=np.float32), np.array([0.75], dtype=np.float32)),
        (
            np.array([[260, 100, 340, 300], [275, 115, 330, 270]], dtype=np.float32),
            np.array([0.70, 0.35], dtype=np.float32),
        ),
        (
            np.array([[340, 100, 420, 300], [350, 110, 410, 260]], dtype=np.float32),
            np.array([0.78, 0.38], dtype=np.float32),
        ),
        (np.array([[420, 100, 500, 300]], dtype=np.float32), np.array([0.82], dtype=np.float32)),
        (np.array([[450, 100, 530, 300]], dtype=np.float32), np.array([0.84], dtype=np.float32)),
        (np.array([[480, 100, 560, 300]], dtype=np.float32), np.array([0.85], dtype=np.float32)),
    ]
    for xyxy, confs in frames:
        tracked = tracker.update(xyxy, confs)
        assert len(tracked) == 1, f"Duplicate box spawned extra track: {tracked}"
        counter.update(tracked, 640, 480)

    assert counter.total_entered == 1
    assert counter.total_exited == 0
    assert counter.currently_inside == 1

    c2 = VirtualLineCounter(LineConfig(orientation="vertical", position=0.5, invert_direction=False))
    c2.update([_box(1, 150, 100, 220, 300, 0.8, 3)], 640, 480)
    c2.update([_box(2, 155, 105, 225, 305, 0.7, 3)], 640, 480)
    c2.update([_box(1, 360, 100, 430, 300, 0.8, 4)], 640, 480)
    c2.update([_box(2, 365, 105, 435, 305, 0.7, 4)], 640, 480)
    c2.update([_box(1, 370, 100, 440, 300, 0.8, 5)], 640, 480)
    c2.update([_box(2, 375, 105, 445, 305, 0.7, 5)], 640, 480)
    c2.update([_box(1, 380, 100, 450, 300, 0.8, 6)], 640, 480)
    c2.update([_box(2, 385, 105, 455, 305, 0.7, 6)], 640, 480)
    assert c2.total_entered == 1


if __name__ == "__main__":
    test_virtual_line_crossing_vertical()
    test_virtual_line_crossing_horizontal_inverted()
    test_abort_in_middle_of_entry_is_not_counted()
    test_counts_only_after_full_body_clears()
    test_walking_from_deadband_and_trail()
    test_walking_tracker_and_crossing_under_fast_walk()
    test_no_overcount_on_duplicate_boxes_or_fast_split()
    test_yolo_tracking_session()
    print("ALL BACKEND TESTS PASSED")
