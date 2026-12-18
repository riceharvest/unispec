"""Tests for `unispec serve` CLI, live τ sparkline HUD, and legacy `--mode` compatibility."""

from __future__ import annotations

import json
import pytest

from unispec.cli import build_serve_command, format_hud_frame, main, render_sparkline


def test_render_sparkline_monotonic() -> None:
    s = render_sparkline([1.0, 1.5, 2.0, 2.5, 3.0], width=10, lo=1.0, hi=3.0)
    assert len(s) == 5
    assert s[0] == "▁"
    assert s[-1] == "█"
    assert render_sparkline([], width=8) == "········"


def test_format_hud_frame_contains_metrics() -> None:
    frame = format_hud_frame(
        model="Qwen/Qwen4-35B-A3B-NVFP4",
        engine="vllm",
        k=5,
        stats={
            "phase": "GEAR-2 ACTIVE",
            "tau_est": 2.68,
            "alpha_ema": 0.67,
            "tok_s": 271.4,
            "swaps_applied": 42,
            "requests_finished": 60,
            "uptime_s": 12.4,
        },
        tau_hist=[1.2, 1.6, 2.1, 2.68],
        tps_hist=[150.0, 190.0, 240.0, 271.4],
    )
    assert "GEAR-2 ACTIVE" in frame
    assert "2.68" in frame
    assert "271.4 tok/s" in frame
    assert "swaps=42" in frame


def test_serve_dry_run_vllm_sglang_llamacpp(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "serve",
            "RadixArk/Qwen4-35B-A3B-NVFP4",
            "--engine",
            "vllm",
            "--k",
            "3",
            "--tp",
            "2",
            "--cache-dir",
            "/tmp/unispec_cache",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "serve" in out["cmd"]
    assert "--speculative-config" in out["cmd"]
    spec = json.loads(out["cmd"][out["cmd"].index("--speculative-config") + 1])
    assert spec["method"] == "unispec"
    assert spec["num_speculative_tokens"] == 3
    assert spec["speculator_options"]["adapter_cache_dir"] == "/tmp/unispec_cache"
    assert out["env_overrides"]["UNISPEC_AUTO_DOWNLOAD"] == "1"

    rc = main(["serve", "Qwen/Qwen3-8B", "--engine", "sglang", "--k", "5", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "sglang.launch_server" in out["cmd"]
    assert out["env_overrides"]["UNISPEC_K"] == "5"

    rc = main(["serve", "/tmp/model.gguf", "--engine", "llamacpp", "--model-path", "/tmp/u.safetensors", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cmd"][1:] == ["/tmp/model.gguf", "/tmp/u.safetensors"]
    assert out["env_overrides"]["UNISPEC_MODEL_PATH"] == "/tmp/u.safetensors"


def test_legacy_mode_cli_still_works(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--mode=local", "--tp-rank=0", "--tp-world-size=1"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "local"
    assert out["mount_af_header_on_this_worker"] is True


def test_bench_scorecard_rendering() -> None:
    from unispec.cli import format_bench_scorecard, render_sparkline

    vals = [110.0, 145.0, 180.0, 210.0, 224.0]
    card = format_bench_scorecard("Qwen/Qwen3-8B", vals, render_sparkline(vals, width=10, lo=0.0))
    assert "UniSpec v1.1 Live Scorecard" in card
    assert "Qwen/Qwen3-8B" in card
    assert "Blind Mount : PASS" in card
    assert "224.0 tok/s" in card


def test_bench_sse_and_concurrency_no_nameerror(capsys):
    import http.server
    import json
    import threading
    from unispec.cli import main

    class _MockSSEHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert body.get("stream") is True
            assert body.get("model") == "test-model"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"content": "hello "}}]},
                {"choices": [{"delta": {"content": "world"}}]},
                {"choices": [], "usage": {"completion_tokens": 12}},
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, format, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        rc = main(
            [
                "bench",
                f"http://127.0.0.1:{port}",
                "--model",
                "test-model",
                "--num-prompts",
                "2",
                "--concurrency",
                "1,2",
                "--max-tokens",
                "16",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "decode" in out
        assert "TTFT" in out
        assert "B=1" in out
        assert "B=2" in out
    finally:
        srv.shutdown()
        srv.server_close()


def test_python_adapter_cache_path_hashes_full_long_model_id(tmp_path):
    from unispec.runtime.runtime import compute_adapter_cache_path

    vocab = [b"a", b"b", b"c"]
    id_a = "/mnt/models/huggingface/very-long-shared-organization-prefix/Qwen3.5-35B-A3B-Q4_K_M.gguf"
    id_b = "/mnt/models/huggingface/very-long-shared-organization-prefix/Qwen3.5-35B-A3B-Q8_0.gguf"
    pa = compute_adapter_cache_path(str(tmp_path), vocab, 2048, model_id=id_a)
    pb = compute_adapter_cache_path(str(tmp_path), vocab, 2048, model_id=id_b)
    assert pa != pb
    assert str(pa).endswith("_d2048.safetensors")
    assert str(pb).endswith("_d2048.safetensors")
