"""HTTP API (standard library only).

    python -m src.api                # http://127.0.0.1:8000

GET  /health    liveness + configuration summary
POST /tickets   one ticket object, or a list of them -> pipeline results
GET  /metrics   Prometheus text format counters (scrape with monitoring/prometheus.yml)
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.pipeline.pipeline import ROOT, SupportPipeline, kill_switch_active
from src.pipeline.env import load_dotenv

load_dotenv()

MAX_BODY = 1_000_000


class State:
    def __init__(self, log_dir: Path):
        self.pipeline = SupportPipeline(log_dir, run_id="API")
        self.lock = threading.Lock()
        self.routes = Counter()
        self.guardrails = Counter()
        self.blocked = 0
        self.latency_sum = 0.0
        self.count = 0
        self.position = 0


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload, ctype="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, indent=2).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep stdout clean
            pass

        def do_GET(self):
            if self.path == "/health":
                p = state.pipeline
                return self._send(200, {"status": "ok", "kill_switch": kill_switch_active(),
                                        "llm_enabled": p.generator.client.enabled,
                                        "intent_threshold": p.classifier.intent_threshold,
                                        "retrieval_threshold": p.retriever.threshold})
            if self.path == "/metrics":
                lines = ["# TYPE cloudserve_tickets_total counter"]
                lines += [f'cloudserve_tickets_total{{route="{r}"}} {n}' for r, n in state.routes.items()]
                lines += ["# TYPE cloudserve_guardrail_activations_total counter"]
                lines += [f'cloudserve_guardrail_activations_total{{check="{c}"}} {n}' for c, n in state.guardrails.items()]
                lines += ["# TYPE cloudserve_blocked_total counter", f"cloudserve_blocked_total {state.blocked}",
                          "# TYPE cloudserve_latency_ms_sum counter", f"cloudserve_latency_ms_sum {state.latency_sum:.2f}",
                          "# TYPE cloudserve_latency_ms_count counter", f"cloudserve_latency_ms_count {state.count}",
                          "# TYPE cloudserve_kill_switch gauge", f"cloudserve_kill_switch {int(kill_switch_active())}"]
                return self._send(200, ("\n".join(lines) + "\n").encode(), "text/plain; version=0.0.4")
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/tickets":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_BODY:
                    return self._send(413, {"error": "request too large"})
                payload = json.loads(self.rfile.read(length).decode("utf-8", errors="replace") or "null")
            except Exception:
                return self._send(400, {"error": "body must be JSON"})
            items = payload if isinstance(payload, list) else [payload]
            out = []
            with state.lock:
                for item in items:
                    r = state.pipeline.process(item, state.position)
                    state.position += 1
                    state.routes[r["route"]] += 1
                    state.blocked += int(bool(r.get("blocked")))
                    state.guardrails.update(r.get("guardrail_activations", []))
                    state.latency_sum += r.get("latency_ms", 0.0)
                    state.count += 1
                    out.append(r)
            return self._send(200, out if isinstance(payload, list) else out[0])
    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description="CloudServe support API")
    ap.add_argument("--host", default=os.environ.get("API_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("API_PORT", "8000")))
    ap.add_argument("--log-dir", default=str(ROOT / "outputs" / "api_logs"))
    args = ap.parse_args(argv)
    state = State(Path(args.log_dir))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"CloudServe support API on http://{args.host}:{args.port}  (decision log: {args.log_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
