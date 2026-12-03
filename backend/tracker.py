"""Motion-aware multi-person tracker tuned for walking people (side, back, and angled views)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import List, Optional, Tuple

import lap
import numpy as np


@dataclass
class TrackedPerson:
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    conf: float
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    missed: int = 0
    last_seen_at: float = field(default_factory=time.monotonic)

    @property
    def width(self) -> float:
        return max(1.0, float(self.bbox[2] - self.bbox[0]))

    @property
    def height(self) -> float:
        return max(1.0, float(self.bbox[3] - self.bbox[1]))

    @property
    def diag(self) -> float:
        return math.hypot(self.width, self.height)

    def predicted_center(self) -> Tuple[float, float]:
        # Damp velocity on missed frames so predictions do not overshoot wildly
        damp = 0.6 ** min(self.missed, 5)
        return (self.cx + self.vx * damp, self.cy + self.vy * damp)

    def update(self, bbox: np.ndarray, conf: float, now: float) -> None:
        new_cx = float((bbox[0] + bbox[2]) * 0.5)
        new_cy = float((bbox[1] + bbox[3]) * 0.5)
        # Smooth velocity estimate (EMA)
        raw_vx = new_cx - self.cx
        raw_vy = new_cy - self.cy
        self.vx = 0.5 * self.vx + 0.5 * raw_vx
        self.vy = 0.5 * self.vy + 0.5 * raw_vy
        self.bbox = bbox.astype(np.float32, copy=True)
        self.cx = new_cx
        self.cy = new_cy
        self.conf = float(conf)
        self.hits += 1
        self.missed = 0
        self.last_seen_at = now


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
    area_b = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
    return inter / (area_a + area_b - inter)


class WalkingPersonTracker:
    """Two-stage (high/low confidence) tracker using IoU + motion-predicted center distance.

    Unlike pure-IoU trackers, this preserves track IDs when people walk briskly across
    8-15 FPS webcam feeds or turn sideways/away without showing their face.
    """

    def __init__(
        self,
        high_conf_thresh: float = 0.30,
        low_conf_thresh: float = 0.16,
        max_missed_frames: int = 20,
        max_lost_seconds: float = 1.6,
    ) -> None:
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.max_missed_frames = max_missed_frames
        self.max_lost_seconds = max_lost_seconds
        self._next_id = 1
        self._tracks: List[TrackedPerson] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def set_conf_threshold(self, conf: float) -> None:
        self.high_conf_thresh = max(0.15, min(0.95, float(conf)))

    def _assign(
        self,
        tracks: List[TrackedPerson],
        dets: List[Tuple[np.ndarray, float]],
        max_cost: float = 0.85,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        n_t = len(tracks)
        n_d = len(dets)
        cost = np.full((n_t, n_d), 1e5, dtype=np.float64)

        for i, trk in enumerate(tracks):
            px, py = trk.predicted_center()
            # Shift track box by predicted velocity for IoU comparison
            dx = px - trk.cx
            dy = py - trk.cy
            pred_box = np.array(
                [trk.bbox[0] + dx, trk.bbox[1] + dy, trk.bbox[2] + dx, trk.bbox[3] + dy],
                dtype=np.float32,
            )

            for j, (dbox, _dconf) in enumerate(dets):
                dcx = float((dbox[0] + dbox[2]) * 0.5)
                dcy = float((dbox[1] + dbox[3]) * 0.5)
                d_w = max(1.0, float(dbox[2] - dbox[0]))
                d_h = max(1.0, float(dbox[3] - dbox[1]))
                ref_scale = max(trk.height, d_h, 80.0)

                dist = math.hypot(dcx - px, dcy - py)
                norm_dist = dist / ref_scale

                # Allow fast normal-speed walking across frame without ID split
                gate = 1.85 + 0.20 * min(trk.missed, 4)
                iou = _bbox_iou(pred_box, dbox)
                if iou < 0.02 and norm_dist > gate:
                    continue

                # Prevent tiny/mismatched boxes from stealing a walking person's track ID
                size_ratio = abs(math.log(max(0.2, trk.height / d_h)))
                if size_ratio > 0.70:
                    continue

                pair_cost = 0.30 * (1.0 - iou) + 0.60 * min(norm_dist / gate, 1.15) + 0.10 * size_ratio
                if pair_cost <= max_cost:
                    cost[i, j] = pair_cost

        _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=max_cost)
        matches: List[Tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        for i, j in enumerate(x):
            if j >= 0 and cost[i, j] <= max_cost:
                matches.append((i, int(j)))
                matched_t.add(i)
                matched_d.add(int(j))

        unmatched_t = [i for i in range(n_t) if i not in matched_t]
        unmatched_d = [j for j in range(n_d) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(self, xyxy: np.ndarray, confs: np.ndarray) -> List[dict]:
        """Update tracks with raw YOLO detections and return active tracked persons."""
        now = time.monotonic()

        high_dets: List[Tuple[np.ndarray, float]] = []
        low_dets: List[Tuple[np.ndarray, float]] = []

        if xyxy is not None and len(xyxy) > 0:
            for box, score in zip(xyxy, confs):
                s = float(score)
                b = np.asarray(box, dtype=np.float32)
                bw = float(b[2] - b[0])
                bh = float(b[3] - b[1])
                if bw < 16.0 or bh < 32.0:
                    continue
                if s >= self.high_conf_thresh:
                    high_dets.append((b, s))
                elif s >= self.low_conf_thresh:
                    low_dets.append((b, s))

        # Stage 1: match active tracks with high-confidence detections
        matches, unmatched_t, unmatched_high_d = self._assign(self._tracks, high_dets, max_cost=0.88)
        for ti, di in matches:
            dbox, dconf = high_dets[di]
            self._tracks[ti].update(dbox, dconf, now)

        # Stage 2: match remaining active tracks with low-confidence detections (side/back/occlusion)
        still_unmatched_t = list(unmatched_t)
        if unmatched_t and low_dets:
            rem_tracks = [self._tracks[i] for i in unmatched_t]
            matches2, rem_unmatched_idx, _ = self._assign(rem_tracks, low_dets, max_cost=0.72)
            matched_sub = set()
            for sub_ti, di in matches2:
                orig_ti = unmatched_t[sub_ti]
                dbox, dconf = low_dets[di]
                self._tracks[orig_ti].update(dbox, dconf, now)
                matched_sub.add(sub_ti)
            still_unmatched_t = [unmatched_t[k] for k in range(len(unmatched_t)) if k not in matched_sub]

        for ti in still_unmatched_t:
            self._tracks[ti].missed += 1

        # Remove stale tracks
        self._tracks = [
            t
            for t in self._tracks
            if t.missed <= self.max_missed_frames and (now - t.last_seen_at) <= self.max_lost_seconds
        ]

        # Spawn new tracks for unmatched high-confidence detections,
        # suppressing duplicate/partial boxes overlapping an already-active person
        active_boxes = [t.bbox for t in self._tracks if t.missed == 0]
        for di in unmatched_high_d:
            dbox, dconf = high_dets[di]
            cx = float((dbox[0] + dbox[2]) * 0.5)
            cy = float((dbox[1] + dbox[3]) * 0.5)

            is_duplicate = False
            for abox in active_boxes:
                if _bbox_iou(dbox, abox) >= 0.25:
                    is_duplicate = True
                    break
                # Center of partial box falls inside an active person box
                if abox[0] <= cx <= abox[2] and abox[1] <= cy <= abox[3]:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue

            self._tracks.append(
                TrackedPerson(
                    track_id=self._next_id,
                    bbox=dbox.copy(),
                    conf=dconf,
                    cx=cx,
                    cy=cy,
                    last_seen_at=now,
                )
            )
            active_boxes.append(dbox)
            self._next_id += 1

        # Return currently detected tracks (missed == 0) so UI draws exact live boxes
        outputs: List[dict] = []
        for trk in self._tracks:
            if trk.missed == 0:
                outputs.append(
                    {
                        "track_id": trk.track_id,
                        "x1": round(float(trk.bbox[0]), 1),
                        "y1": round(float(trk.bbox[1]), 1),
                        "x2": round(float(trk.bbox[2]), 1),
                        "y2": round(float(trk.bbox[3]), 1),
                        "conf": round(float(trk.conf), 3),
                        "hits": trk.hits,
                    }
                )
        return outputs
