from __future__ import annotations

from dataclasses import replace

from video_enhancer.detection.schemas import CandidateDetection, TargetMatch


class TargetTracker:
    """Smooths matched boxes and keeps a short-lived track between inferences."""

    def __init__(self, max_misses: int = 5) -> None:
        self._max_misses = max(0, max_misses)
        self._current: TargetMatch | None = None
        self._misses = 0
        self._next_track_id = 1

    def reset(self) -> None:
        self._current = None
        self._misses = 0

    @staticmethod
    def _smooth_box(
        previous: tuple[int, int, int, int],
        current: tuple[int, int, int, int],
        stability: float,
    ) -> tuple[int, int, int, int]:
        keep = min(max(float(stability), 0.0), 0.95)
        return tuple(
            int(round(keep * old + (1.0 - keep) * new))
            for old, new in zip(previous, current, strict=True)
        )

    def update(self, match: TargetMatch, *, stability: float) -> TargetMatch:
        previous = self._current
        if previous is None or previous.object_id != match.object_id:
            track_id = self._next_track_id
            self._next_track_id += 1
            tracked = replace(match, track_id=track_id, tracking_only=False)
        else:
            box = self._smooth_box(
                previous.candidate.xyxy,
                match.candidate.xyxy,
                stability,
            )
            candidate = replace(match.candidate, xyxy=box)
            tracked = replace(
                match,
                candidate=candidate,
                track_id=previous.track_id,
                tracking_only=False,
            )
        self._current = tracked
        self._misses = 0
        return tracked

    def miss(self) -> TargetMatch | None:
        if self._current is None:
            return None
        self._misses += 1
        if self._misses > self._max_misses:
            self.reset()
            return None
        self._current = replace(self._current, tracking_only=True)
        return self._current

    def between_inferences(self) -> TargetMatch | None:
        if self._current is None:
            return None
        return replace(self._current, tracking_only=True)
