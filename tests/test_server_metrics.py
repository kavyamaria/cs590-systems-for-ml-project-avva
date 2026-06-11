import json

from scripts import server_metrics
from scripts.server_metrics import ServerMetricsCollector, metrics_url_from_base_url


def test_metrics_url_from_base_url_replaces_v1_path():
    assert (
        metrics_url_from_base_url("http://10.0.0.2:8000/v1")
        == "http://10.0.0.2:8000/metrics"
    )


def test_metrics_url_from_base_url_preserves_host_only():
    assert (
        metrics_url_from_base_url("http://10.0.0.2:8000")
        == "http://10.0.0.2:8000/metrics"
    )


def test_should_collect_server_metrics_defaults_false_for_openai(monkeypatch):
    monkeypatch.delenv("AVVA_COLLECT_SERVER_METRICS", raising=False)

    assert (
        server_metrics.should_collect_server_metrics("https://api.openai.com/v1")
        is False
    )


def test_should_collect_server_metrics_defaults_true_for_vllm(monkeypatch):
    monkeypatch.delenv("AVVA_COLLECT_SERVER_METRICS", raising=False)

    assert server_metrics.should_collect_server_metrics("http://10.0.0.2:8000/v1") is True


def test_collector_writes_snapshot_and_index(tmp_path, monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b"vllm:test_metric 1\n"

    def fake_urlopen(_request, timeout):
        assert timeout == 3
        return FakeResponse()

    monkeypatch.setattr(server_metrics, "urlopen", fake_urlopen)

    collector = ServerMetricsCollector(
        metrics_url="http://10.0.0.2:8000/metrics",
        output_dir=tmp_path,
        timeout_s=3,
    )
    record = collector.collect_once()

    assert record["ok"] is True
    snapshot = tmp_path / "metrics_000001_"  # prefix check below
    paths = list(tmp_path.glob(f"{snapshot.name}*.prom"))
    assert len(paths) == 1
    assert paths[0].read_text() == "vllm:test_metric 1\n"

    index = [
        json.loads(line)
        for line in (tmp_path / "metrics_index.jsonl").read_text().splitlines()
    ]
    assert index[0]["ok"] is True
    assert index[0]["n_bytes"] == len(b"vllm:test_metric 1\n")
