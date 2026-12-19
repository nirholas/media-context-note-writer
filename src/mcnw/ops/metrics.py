"""In-process metrics exported in Prometheus text format."""

from __future__ import annotations

import threading
import time
from collections import defaultdict


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[str, float] = {}
        self.started_at = time.time()

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] += value

    def set(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = value

    def get(self, name: str, **labels: str) -> float:
        with self._lock:
            if labels:
                return self._counters.get((name, tuple(sorted(labels.items()))), 0.0)
            if name in self._gauges:
                return self._gauges[name]
            return sum(v for (n, _), v in self._counters.items() if n == name)

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            seen: set[str] = set()
            for (name, labels), value in sorted(self._counters.items()):
                if name not in seen:
                    lines.append(f"# TYPE mcnw_{name} counter")
                    seen.add(name)
                lab = ",".join(f'{k}="{_esc(v)}"' for k, v in labels)
                lines.append(f"mcnw_{name}{{{lab}}} {value}" if lab else f"mcnw_{name} {value}")
            for name, value in sorted(self._gauges.items()):
                lines.append(f"# TYPE mcnw_{name} gauge")
                lines.append(f"mcnw_{name} {value}")
        lines.append("# TYPE mcnw_uptime_seconds gauge")
        lines.append(f"mcnw_uptime_seconds {time.time() - self.started_at:.0f}")
        return "\n".join(lines) + "\n"


def _esc(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


METRICS = Metrics()
