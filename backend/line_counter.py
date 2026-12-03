"""Full-body zone crossing counter and occupancy tracker for CONFINEGUARD AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import time
from typing import Dict, List, Literal, Optional, Tuple


Orientation = Literal["vertical", "horizontal"]


@dataclass
class LineConfig:
    orientation: Orientation = "vertical"
    position: float = 0.5
    invert_direction: bool = False
    max_occupancy: int = 5
    deadband: float = 0.05

    def clamp(self) -> None:
        self.position = max(0.1, min(0.9, float(self.position)))
        self.max_occupancy = max(1, int(self.max_occupancy))
        self.deadband = max(0.01, min(0.15, float(self.deadband)))


@dataclass
class TrackState:
    last_side: Optional[int] = None  # last fully-cleared side: -1 or +1
    last_seen_at: float = 0.0
    last_cross_at: float = 0.0
    zone_label: str = "OUTSIDE"
    dest_side: Optional[int] = None
    dest_hits: int = 0
    trail: List[tuple[float, float]] = field(default_factory=list)


@dataclass
class CrossingEvent:
    event_id: int
    track_id: int
    event_type: Literal["ENTER", "EXIT"]
    timestamp: str
    total_entered: int
    total_exited: int
    currently_inside: int

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "track_id": self.track_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "total_entered": self.total_entered,
            "total_exited": self.total_exited,
            "currently_inside": self.currently_inside,
        }


class VirtualLineCounter:
    """Counts a crossing only after the entire person box is fully on the destination side.

    Mid-line straddles are treated as in-transit. Turning back before the body fully
    clears the destination zone does not increment ENTER or EXIT.
    """

    # Consecutive fully-cleared destination frames required before counting
    CONFIRM_FRAMES = 3

    def __init__(self, config: Optional[LineConfig] = None) -> None:
        self.config: LineConfig = config or LineConfig()
        self.config.clamp()
        self.total_entered: int = 0
        self.total_exited: int = 0
        self._currently_inside: int = 0
        self._tracks: Dict[int, TrackState] = {}
        self._events: List[CrossingEvent] = []
        self._next_event_id: int = 1
        self._recent_crossings: List[Tuple[float, str, float, float]] = []

    @property
    def currently_inside(self) -> int:
        return self._currently_inside

    def update_config(
        self,
        orientation: Optional[Orientation] = None,
        position: Optional[float] = None,
        invert_direction: Optional[bool] = None,
        max_occupancy: Optional[int] = None,
    ) -> None:
        line_geometry_changed = False
        if orientation in ("vertical", "horizontal") and orientation != self.config.orientation:
            self.config.orientation = orientation
            line_geometry_changed = True
        if position is not None:
            new_pos = max(0.1, min(0.9, float(position)))
            if abs(new_pos - self.config.position) > 1e-4:
                self.config.position = new_pos
                line_geometry_changed = True
        if invert_direction is not None:
            self.config.invert_direction = bool(invert_direction)
        if max_occupancy is not None:
            self.config.max_occupancy = max(1, int(max_occupancy))

        if line_geometry_changed:
            for track in self._tracks.values():
                track.last_side = None
                track.dest_side = None
                track.dest_hits = 0

    def reset_counts(self) -> None:
        self.total_entered = 0
        self.total_exited = 0
        self._currently_inside = 0
        self._events.clear()
        self._tracks.clear()
        self._recent_crossings.clear()

    def _side_to_zone(self, side: int) -> str:
        enter_side = -1 if self.config.invert_direction else 1
        return "INSIDE" if side == enter_side else "OUTSIDE"

    def _classify_full_body_side(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame_w: int,
        frame_h: int,
    ) -> Optional[int]:
        """Return -1 / +1 only when the entire bounding box has cleared the line.

        Returns None while any part of the person still overlaps the gate.
        """
        band = self.config.deadband
        if self.config.orientation == "vertical":
            line = self.config.position * frame_w
            box_w = max(1.0, x2 - x1)
            clearance = max(band * frame_w, 0.15 * box_w, 8.0)
            if x2 <= line - clearance:
                return -1
            if x1 >= line + clearance:
                return 1
            return None

        line = self.config.position * frame_h
        box_h = max(1.0, y2 - y1)
        clearance = max(band * frame_h, 0.15 * box_h, 8.0)
        if y2 <= line - clearance:
            return -1
        if y1 >= line + clearance:
            return 1
        return None

    def _is_duplicate_crossing(self, event_type: str, nx: float, ny: float, now: float) -> bool:
        self._recent_crossings = [c for c in self._recent_crossings if now - c[0] <= 0.50]
        for ts, etype, prev_nx, prev_ny in self._recent_crossings:
            if etype == event_type and math.hypot(nx - prev_nx, ny - prev_ny) < 0.14:
                return True
        return False

    def _record_crossing(
        self,
        track_id: int,
        from_side: int,
        to_side: int,
        state: TrackState,
        nx: float,
        ny: float,
        now: float,
    ) -> Optional[dict]:
        enter_direction = (-1, 1) if not self.config.invert_direction else (1, -1)
        event_type: Literal["ENTER", "EXIT"] = (
            "ENTER" if (from_side, to_side) == enter_direction else "EXIT"
        )

        if self._is_duplicate_crossing(event_type, nx, ny, now):
            state.last_cross_at = now
            return None

        if event_type == "ENTER":
            self.total_entered += 1
            self._currently_inside += 1
        else:
            self.total_exited += 1
            self._currently_inside = max(0, self._currently_inside - 1)

        self._recent_crossings.append((now, event_type, nx, ny))
        state.last_cross_at = now
        evt = CrossingEvent(
            event_id=self._next_event_id,
            track_id=track_id,
            event_type=event_type,
            timestamp=datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S"),
            total_entered=self.total_entered,
            total_exited=self.total_exited,
            currently_inside=self.currently_inside,
        )
        self._next_event_id += 1
        self._events.insert(0, evt)
        if len(self._events) > 50:
            self._events = self._events[:50]
        return evt.to_dict()

    def update(self, detections: List[dict], frame_width: int, frame_height: int) -> List[dict]:
        """Update occupancy from tracked person boxes using full-body zone clears."""
        now = time.monotonic()
        new_events: List[dict] = []
        w = max(1, frame_width)
        h = max(1, frame_height)

        for det in detections:
            track_id = int(det["track_id"])
            x1 = float(det["x1"])
            y1 = float(det["y1"])
            x2 = float(det["x2"])
            y2 = float(det["y2"])
            cx = (x1 + x2) * 0.5
            cy = y1 + 0.65 * (y2 - y1)
            nx = cx / w
            ny = cy / h
            det["cx"] = round(cx, 1)
            det["cy"] = round(cy, 1)
            det["nx"] = round(nx, 4)
            det["ny"] = round(ny, 4)

            hits = int(det.get("hits", 3))
            side = self._classify_full_body_side(x1, y1, x2, y2, w, h)

            state = self._tracks.get(track_id)
            if state is None:
                state = TrackState(
                    last_side=side if hits >= 2 else None,
                    last_seen_at=now,
                    trail=[(round(cx, 1), round(cy, 1))],
                )
                if side is not None:
                    state.zone_label = self._side_to_zone(side)
                else:
                    state.zone_label = "CROSSING"
                self._tracks[track_id] = state
            else:
                state.last_seen_at = now
                state.trail.append((round(cx, 1), round(cy, 1)))
                if len(state.trail) > 8:
                    state.trail = state.trail[-8:]

                if side is None:
                    # Body still overlaps the gate — in transit, not a completed entry/exit.
                    state.dest_side = None
                    state.dest_hits = 0
                    state.zone_label = "CROSSING"
                elif hits >= 2:
                    if state.last_side is None:
                        state.last_side = side
                        state.dest_side = None
                        state.dest_hits = 0
                        state.zone_label = self._side_to_zone(side)
                    elif side == state.last_side:
                        state.dest_side = None
                        state.dest_hits = 0
                        state.zone_label = self._side_to_zone(side)
                    else:
                        if state.dest_side == side:
                            state.dest_hits += 1
                        else:
                            state.dest_side = side
                            state.dest_hits = 1
                        state.zone_label = "CROSSING"
                        if state.dest_hits >= self.CONFIRM_FRAMES and (now - state.last_cross_at >= 0.45):
                            recorded = self._record_crossing(
                                track_id, state.last_side, side, state, nx, ny, now
                            )
                            if recorded is not None:
                                new_events.append(recorded)
                            state.last_side = side
                            state.dest_side = None
                            state.dest_hits = 0
                            state.zone_label = self._side_to_zone(side)

            det["zone"] = state.zone_label
            det["trail"] = [[pt[0], pt[1]] for pt in state.trail]

        stale_ids = [tid for tid, st in self._tracks.items() if now - st.last_seen_at > 15.0]
        for tid in stale_ids:
            del self._tracks[tid]

        return new_events

    def snapshot(self) -> dict:
        inside = self.currently_inside
        return {
            "total_entered": self.total_entered,
            "total_exited": self.total_exited,
            "currently_inside": inside,
            "max_occupancy": self.config.max_occupancy,
            "over_capacity": inside > self.config.max_occupancy,
            "line": {
                "orientation": self.config.orientation,
                "position": self.config.position,
                "invert_direction": self.config.invert_direction,
            },
            "recent_events": [e.to_dict() for e in self._events[:20]],
        }
