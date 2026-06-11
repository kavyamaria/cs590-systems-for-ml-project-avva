"""Collect vLLM Prometheus metrics snapshots during AVVA benchmark runs."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


def _bool_from_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def should_collect_server_metrics(base_url: str | None = None) -> bool:
    """Default to collecting metrics for non-OpenAI backends."""
    if os.getenv("AVVA_COLLECT_SERVER_METRICS") is not None:
        return _bool_from_env("AVVA_COLLECT_SERVER_METRICS")

    resolved = base_url or os.getenv("AVVA_BASE_URL", "")
    if not resolved:
        return False
    return "api.openai.com" not in resolved


def metrics_url_from_base_url(base_url: str) -> str:
    """Convert an OpenAI-compatible base URL to the server /metrics endpoint."""
    parsed = urlsplit(base_url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid AVVA_BASE_URL for metrics collection: {base_url!r}")
    return urlunsplit((parsed.scheme, parsed.netloc, "/metrics", "", ""))


@dataclass
class ServerMetricsCollector:
    """Periodically write vLLM /metrics snapshots to a run output directory."""

    metrics_url: str
    output_dir: Path
    interval_s: float = 10.0
    timeout_s: float = 5.0
    model: str = ""
    condition: str = ""
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _sequence: int = field(default=0, init=False)
    _index_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.output_dir / "metrics_index.jsonl"

    def start(self) -> "ServerMetricsCollector":
        self.write_metadata()
        self._thread = threading.Thread(
            target=self._run,
            name="avva-server-metrics",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self, collect_final: bool = True) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(self.timeout_s + 1, 2))
        if collect_final:
            self.collect_once()

    def write_metadata(self) -> None:
        metadata = {
            "metrics_url": self.metrics_url,
            "interval_s": self.interval_s,
            "timeout_s": self.timeout_s,
            "model": self.model,
            "condition": self.condition,
            "started_ts": time.time(),
        }
        (self.output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )

    def collect_once(self) -> dict:
        ts = time.time()
        self._sequence += 1
        record = {
            "sequence": self._sequence,
            "ts": ts,
            "metrics_url": self.metrics_url,
            "ok": False,
            "path": "",
            "error": "",
            "n_bytes": 0,
        }

        try:
            request = Request(self.metrics_url, headers={"User-Agent": "avva-metrics/1.0"})
            with urlopen(request, timeout=self.timeout_s) as response:
                body = response.read()
            path = self.output_dir / f"metrics_{self._sequence:06d}_{int(ts)}.prom"
            path.write_bytes(body)
            record.update(ok=True, path=str(path), n_bytes=len(body))
        except (OSError, URLError, TimeoutError) as exc:
            record["error"] = str(exc)

        with self._index_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def _run(self) -> None:
        self.collect_once()
        while not self._stop_event.wait(self.interval_s):
            self.collect_once()
