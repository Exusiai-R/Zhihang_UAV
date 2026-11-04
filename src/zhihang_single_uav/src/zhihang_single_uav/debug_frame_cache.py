"""Bounded exact-header image cache for development evidence only."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, Optional, Tuple, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class FrameKey:
    secs: int
    nsecs: int
    frame_id: str


class ExactFrameCache(Generic[T]):
    def __init__(self, capacity: int = 3) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1 or capacity > 16:
            raise ValueError("capacity must be an integer in [1, 16]")
        self.capacity = capacity
        self._frames: "OrderedDict[FrameKey, T]" = OrderedDict()

    def put(self, key: FrameKey, value: T) -> None:
        if not isinstance(key, FrameKey):
            raise ValueError("key must be FrameKey")
        self._frames.pop(key, None)
        self._frames[key] = value
        while len(self._frames) > self.capacity:
            self._frames.popitem(last=False)

    def pop(self, key: FrameKey) -> Optional[T]:
        return self._frames.pop(key, None)

    def __len__(self) -> int:
        return len(self._frames)
