"""HTTP inference for the saved WGAN-GP generators.

Run from the repository root:

    python inference/server.py

Open http://127.0.0.1:8765/ to generate DNA or RNA. The affinity endpoint is a
local stand-in so the call exists. It is not a reliable affinity: the validation
cascade is not attached, external weights stay unpublished, and docking or MD
need a cluster. Generation is the result this service is for.

Torch and scikit-learn live in different interpreters on this machine, so the
server restarts itself where torch is installed and scores the stand-in in a
second local process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
WEIGHTS = ROOT / "Aptamer-Generation" / "weights"
BINDING_DIR = HERE / "weights"
PAGE = (HERE / "page.html").read_text(encoding="utf-8")
HOST = "127.0.0.1"
PORT = 8765
ARTICLE_PYTHON = Path(
    os.environ.get(
        "APTAMER_TORCH_PYTHON",
        r"D:\codes\Article\GAN\article\Scripts\python.exe",
    )
)
AMINO = set("ACDEFGHIKLMNPQRSTVWY")
MAX_N = 64

SERVICE = None
BACKEND = None


def clean_protein(sequence: str) -> str:
    return "".join(char for char in str(sequence).upper() if char in AMINO)


def gc_fraction(sequence: str) -> float:
    if not sequence:
        return 0.0
    return round((sequence.count("G") + sequence.count("C")) / len(sequence), 4)


class BindingBackend:
    """In-process scikit-learn, or a py -3 worker when this interpreter has no sklearn."""

    def __init__(self) -> None:
        self.local = None
        self.proc = None
        self.lock = threading.Lock()
        self.errors: list[str] = []
        try:
            from binding import BindingModel
        except ImportError:
            self._start_worker()
            return
        self.local = {
            alphabet: BindingModel(BINDING_DIR / f"binding_{alphabet}.joblib")
            for alphabet in ("dna", "rna")
        }

    def _command(self) -> list[str]:
        override = os.environ.get("APTAMER_SKLEARN_PYTHON")
        if override:
            return [override, str(HERE / "binding_worker.py")]
        return ["py", "-3", str(HERE / "binding_worker.py")]

    def _start_worker(self) -> None:
        self.proc = subprocess.Popen(
            self._command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=str(HERE),
            env=clean_python_env(),
        )
        assert self.proc.stderr is not None
        threading.Thread(target=self._drain, daemon=True).start()
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            detail = "".join(self.errors).strip() or "binding worker exited"
            raise RuntimeError(detail)
        ready = json.loads(line)
        if not ready.get("ok"):
            raise RuntimeError(ready.get("error", "binding worker failed"))

    def _drain(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            self.errors.append(line)

    def score(self, alphabet: str, aptamers: list[str], protein: str) -> tuple[list[float], float]:
        if alphabet not in ("dna", "rna"):
            raise ValueError("alphabet must be dna or rna")
        if self.local is not None:
            model = self.local[alphabet]
            return model.probabilities(aptamers, protein), model.threshold
        request = json.dumps(
            {"alphabet": alphabet, "aptamers": aptamers, "protein": protein},
            ensure_ascii=False,
        )
        with self.lock:
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(request + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("binding worker stopped")
        payload = json.loads(line)
        if not payload.get("ok"):
            raise ValueError(payload.get("error", "binding failed"))
        return payload["scores"], float(payload["threshold"])

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


def attach_scores(rows: list[dict], alphabet: str, protein: str) -> float:
    assert BACKEND is not None
    cleaned = clean_protein(protein)
    if not cleaned:
        raise ValueError("target_seq must contain amino-acid letters")
    scores, threshold = BACKEND.score(alphabet, [row["sequence"] for row in rows], cleaned)
    for row, score in zip(rows, scores):
        row["binding_probability"] = score
        row["binding_label"] = int(score >= threshold)
    return threshold


def parse_sequences(payload: dict) -> list[str]:
    raw = payload.get("sequences")
    if isinstance(raw, str):
        sequences = [line.strip() for line in raw.splitlines() if line.strip()]
    elif isinstance(raw, list):
        sequences = [str(item).strip() for item in raw if str(item).strip()]
    else:
        raise ValueError("sequences must be a list of strings")
    if not sequences or len(sequences) > MAX_N:
        raise ValueError(f"sequences must contain from 1 to {MAX_N} rows")
    return sequences


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, payload: dict | str, content_type: str) -> None:
        if isinstance(payload, str):
            body = payload.encode("utf-8")
        else:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, payload, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
            return
        if path != "/health":
            self._json(404, {"error": "not found"})
            return
        assert SERVICE is not None and BACKEND is not None
        self._json(
            200,
            {
                "status": "ok",
                "device": str(SERVICE.device),
                "models": sorted(SERVICE.models),
                "binding": ["dna", "rna"],
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/generate", "/affinity"):
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length > 2_000_000:
            self._json(422, {"error": "request is too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            if path == "/generate":
                body = self._generate(payload)
            else:
                body = self._affinity(payload)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self._json(422, {"error": str(exc), "max_n": MAX_N})
            return
        except RuntimeError as exc:
            self._json(500, {"error": str(exc)})
            return
        self._json(200, body)

    def _generate(self, payload: dict) -> dict:
        assert SERVICE is not None
        alphabet = str(payload.get("alphabet", "")).lower()
        n = int(payload["n"])
        seed = payload.get("seed")
        seed = None if seed is None else int(seed)
        protein = payload.get("target_seq")
        protein = None if protein is None else str(protein).strip()
        started = time.perf_counter()
        rows = SERVICE.generate(alphabet, n, seed)
        threshold = None
        if protein:
            threshold = attach_scores(rows, alphabet, protein)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return _body(alphabet, rows, elapsed_ms, threshold)

    def _affinity(self, payload: dict) -> dict:
        alphabet = str(payload.get("alphabet", "")).lower()
        if alphabet not in ("dna", "rna"):
            raise ValueError("alphabet must be dna or rna")
        protein = str(payload.get("target_seq", "")).strip()
        started = time.perf_counter()
        rows = [
            {"sequence": sequence, "length": len(sequence), "gc": gc_fraction(sequence)}
            for sequence in parse_sequences(payload)
        ]
        threshold = attach_scores(rows, alphabet, protein)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return _body(alphabet, rows, elapsed_ms, threshold)


def _body(alphabet: str, rows: list[dict], elapsed_ms: float, threshold: float | None) -> dict:
    lengths = [row["length"] for row in rows]
    gcs = [row["gc"] for row in rows]
    body = {
        "alphabet": alphabet,
        "n": len(rows),
        "mean_length": round(sum(lengths) / len(lengths), 2),
        "mean_gc": round(sum(gcs) / len(gcs), 4),
        "elapsed_ms": round(elapsed_ms, 2),
        "sequences": rows,
    }
    if threshold is not None:
        body["threshold"] = round(threshold, 4)
        body["mean_binding_probability"] = round(
            sum(row["binding_probability"] for row in rows) / len(rows),
            4,
        )
    return body


def clean_python_env() -> dict[str, str]:
    skip = {"PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV"}
    env = {key: value for key, value in os.environ.items() if key not in skip}
    env["PYTHONUNBUFFERED"] = "1"
    return env


def ensure_torch() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        if Path(sys.executable).resolve() == ARTICLE_PYTHON.resolve():
            raise SystemExit("torch is missing in the article interpreter") from None
        if not ARTICLE_PYTHON.exists():
            raise SystemExit(
                "torch is not installed. Set APTAMER_TORCH_PYTHON to an interpreter that has it."
            ) from None
        env = os.environ.copy()
        env.setdefault("APTAMER_SKLEARN_PYTHON", sys.executable)
        print(f"restarting with {ARTICLE_PYTHON}", flush=True)
        raise SystemExit(
            subprocess.call(
                [str(ARTICLE_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
                env=env,
            )
        ) from None


def main() -> None:
    global SERVICE, BACKEND
    ensure_torch()
    from model import GeneratorService

    SERVICE = GeneratorService(WEIGHTS)
    BACKEND = BindingBackend()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"listening on http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        BACKEND.close()
        server.server_close()


if __name__ == "__main__":
    main()
