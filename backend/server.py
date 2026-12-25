"""WaveGNM Full-Stack Backend (Python stdlib, zero external dependencies).

Provides:
- GET /health
- GET /api/v1/gnm/spec (parsed from assets/gnm_head_mobile.bin.gz)
- POST /api/v1/sessions (validated & clamped GNM Head state persisted in SQLite)
- GET /api/v1/sessions (recent 3D head reconstructions)
- GET /api/v1/sessions/<id>/obj (real-time deformed 17,821-vertex GNM v4 .obj mesh)
- GET / (lightweight Web Studio dashboard)
"""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import re
import sqlite3
import struct
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ASSET_PATH = ROOT_DIR / "app" / "src" / "main" / "assets" / "gnm_head_mobile.bin.gz"
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "wavegnm.db"

MAX_BODY_BYTES = 256 * 1024
ANATOMICAL_REGIONS = {
    0: "skin",
    1: "eye_sclera",
    2: "eye_iris",
    3: "eye_pupil",
    4: "teeth",
    5: "gums",
    6: "tongue",
}


def _half_to_float(bits: int) -> float:
    sign = (bits & 0x8000) << 16
    exp = (bits & 0x7C00) >> 10
    mant = bits & 0x03FF
    if exp == 0:
        if mant == 0:
            return struct.unpack("<f", struct.pack("<I", sign))[0]
        e = 127 - 14
        while (mant & 0x0400) == 0:
            mant <<= 1
            e -= 1
        mant &= 0x03FF
        return struct.unpack("<f", struct.pack("<I", sign | (e << 23) | (mant << 13)))[0]
    if exp == 31:
        return struct.unpack("<f", struct.pack("<I", sign | 0x7F800000 | (mant << 13)))[0]
    return struct.unpack("<f", struct.pack("<I", sign | ((exp + 112) << 23) | (mant << 13)))[0]


def load_gnm_header_and_mesh(asset_path: Path = DEFAULT_ASSET_PATH) -> dict[str, Any]:
    raw = gzip.open(asset_path, "rb").read()
    if raw[:4] != b"GNM1" or len(raw) < 20:
        raise ValueError("Invalid GNM1 binary asset")
    nv, nt, nid, nexp = struct.unpack_from("<4I", raw, 4)
    off = 20
    pos_bytes = nv * 3 * 4
    positions = struct.unpack_from(f"<{nv * 3}f", raw, off)
    off += pos_bytes
    off += nv  # region_ids
    tri_indices = struct.unpack_from(f"<{nt * 3}H", raw, off)
    off += nt * 3 * 2
    id_count = nid * nv * 3
    id_halves = struct.unpack_from(f"<{id_count}H", raw, off)
    off += id_count * 2
    exp_count = nexp * nv * 3
    exp_halves = struct.unpack_from(f"<{exp_count}H", raw, off)
    return {
        "num_vertices": nv,
        "num_triangles": nt,
        "num_id_basis": nid,
        "num_expr_basis": nexp,
        "positions": list(positions),
        "tri_indices": tri_indices,
        "id_basis": [_half_to_float(h) for h in id_halves],
        "expr_basis": [_half_to_float(h) for h in exp_halves],
    }


def _clamp(val: Any, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if f != f:  # NaN check
        return default
    return max(lo, min(hi, f))


def sanitize_session_payload(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("JSON object required")
    ident = data.get("identity") if isinstance(data.get("identity"), dict) else {}
    expr = data.get("expression") if isinstance(data.get("expression"), dict) else {}
    pose = data.get("pose") if isinstance(data.get("pose"), dict) else {}
    source = str(data.get("source", "live_camera"))[:32]
    if source not in {"live_camera", "photo", "video", "audio_wave", "web"}:
        source = "live_camera"
    label = re.sub(r"[^a-zA-Z0-9 _.-]", "", str(data.get("label", "WaveGNM Head")))[:48] or "WaveGNM Head"

    return {
        "label": label,
        "source": source,
        "identity": {
            "faceWidth": _clamp(ident.get("faceWidth"), -1.0, 1.0),
            "jawWidth": _clamp(ident.get("jawWidth"), -1.0, 1.0),
            "noseProminence": _clamp(ident.get("noseProminence"), -1.0, 1.0),
            "browRidge": _clamp(ident.get("browRidge"), -1.0, 1.0),
            "faceLength": _clamp(ident.get("faceLength"), -1.0, 1.0),
        },
        "expression": {
            "jawOpen": _clamp(expr.get("jawOpen"), 0.0, 1.0),
            "mouthSmile": _clamp(expr.get("mouthSmile"), 0.0, 1.0),
            "mouthFunnel": _clamp(expr.get("mouthFunnel"), 0.0, 1.0),
            "browRaise": _clamp(expr.get("browRaise"), -0.5, 1.0),
            "eyeBlinkLeft": _clamp(expr.get("eyeBlinkLeft"), 0.0, 1.0),
            "eyeBlinkRight": _clamp(expr.get("eyeBlinkRight"), 0.0, 1.0),
            "tongueOut": _clamp(expr.get("tongueOut"), 0.0, 1.0),
        },
        "pose": {
            "yawDeg": _clamp(pose.get("yawDeg"), -45.0, 45.0),
            "pitchDeg": _clamp(pose.get("pitchDeg"), -35.0, 35.0),
            "rollDeg": _clamp(pose.get("rollDeg"), -35.0, 35.0),
            "gazeYawDeg": _clamp(pose.get("gazeYawDeg"), -25.0, 25.0),
            "gazePitchDeg": _clamp(pose.get("gazePitchDeg"), -25.0, 25.0),
        },
        "skinRgb": [
            _clamp(data.get("skinR"), 0.1, 1.0, 0.86),
            _clamp(data.get("skinG"), 0.1, 1.0, 0.72),
            _clamp(data.get("skinB"), 0.1, 1.0, 0.63),
        ],
    }


def export_session_obj(mesh: dict[str, Any], state: dict[str, Any]) -> str:
    nv = mesh["num_vertices"]
    stride = nv * 3
    pos = list(mesh["positions"])
    ident = state["identity"]
    expr = state["expression"]
    id_w = [ident["faceWidth"], ident["jawWidth"], ident["noseProminence"], ident["browRidge"], ident["faceLength"], 0.0]
    exp_w = [expr["jawOpen"], expr["mouthSmile"], expr["mouthFunnel"], expr["eyeBlinkLeft"], expr["eyeBlinkRight"], expr["tongueOut"]]

    for k, w in enumerate(id_w[: mesh["num_id_basis"]]):
        if abs(w) > 1e-4:
            base = k * stride
            basis = mesh["id_basis"]
            for i in range(stride):
                pos[i] += w * basis[base + i]
    for k, w in enumerate(exp_w[: mesh["num_expr_basis"]]):
        if abs(w) > 1e-4:
            base = k * stride
            basis = mesh["expr_basis"]
            for i in range(stride):
                pos[i] += w * basis[base + i]

    lines = [f"# WaveGNM Backend OBJ Export (vertices={nv}, source={state['source']})"]
    for i in range(0, stride, 3):
        lines.append(f"v {pos[i]:.5f} {pos[i + 1]:.5f} {pos[i + 2]:.5f}")
    tris = mesh["tri_indices"]
    for i in range(0, len(tris), 3):
        lines.append(f"f {tris[i] + 1} {tris[i + 1] + 1} {tris[i + 2] + 1}")
    return "\n".join(lines) + "\n"


class SessionStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )"""
            )

    def _conn(self) -> contextlib.AbstractContextManager[sqlite3.Connection]:
        @contextlib.contextmanager
        def _managed():
            conn = sqlite3.connect(self.db_path)
            try:
                with conn:
                    yield conn
            finally:
                conn.close()
        return _managed()

    def create(self, state: dict[str, Any]) -> dict[str, Any]:
        ts = int(time.time())
        raw = json.dumps(state)
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (created_at, label, source, payload_json) VALUES (?, ?, ?, ?)",
                (ts, state["label"], state["source"], raw),
            )
            sid = cur.lastrowid
        return {"id": sid, "created_at": ts, **state}

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, created_at, payload_json FROM sessions ORDER BY id DESC LIMIT ?",
                (max(1, min(100, limit)),),
            ).fetchall()
        return [{"id": r[0], "created_at": r[1], **json.loads(r[2])} for r in rows]

    def get(self, sid: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, created_at, payload_json FROM sessions WHERE id = ?", (sid,)
            ).fetchone()
        if not row:
            return None
        return {"id": row[0], "created_at": row[1], **json.loads(row[2])}


WEB_DASHBOARD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>WaveGNM Full-Stack Studio</title>
<style>body{font-family:system-ui,sans-serif;background:#0b1020;color:#f1f5f9;max-width:860px;margin:2rem auto;padding:0 1rem}
h1{color:#4cc9f0}table{width:100%;border-collapse:collapse;margin-top:1rem}th,td{padding:.6rem;border-bottom:1px solid #1e293b;text-align:left}
a{color:#f72585;text-decoration:none}code{background:#131b33;padding:.15rem .4rem;border-radius:4px}</style></head>
<body><h1>WaveGNM Full-Stack Studio</h1>
<p>Google GNM v4 Head Backend (17,821 vertices / 35,324 triangles / 729 GLR landmarks).</p>
<div id="spec">Loading spec...</div>
<table><thead><tr><th>ID</th><th>Label</th><th>Source</th><th>Jaw/Smile</th><th>OBJ</th></tr></thead><tbody id="rows"></tbody></table>
<script>
fetch('/api/v1/gnm/spec').then(r=>r.json()).then(s=>{document.getElementById('spec').innerHTML='<code>'+s.num_vertices+' verts</code> <code>'+s.num_triangles+' tris</code> <code>GLR '+s.glr_landmarks+' pts</code>';});
fetch('/api/v1/sessions').then(r=>r.json()).then(d=>{document.getElementById('rows').innerHTML=(d.sessions||[]).map(s=>`<tr><td>#${s.id}</td><td>${s.label}</td><td>${s.source}</td><td>${s.expression.jawOpen.toFixed(2)} / ${s.expression.mouthSmile.toFixed(2)}</td><td><a href="/api/v1/sessions/${s.id}/obj">Download .obj</a></td></tr>`).join('')||'<tr><td colspan="5">No synced sessions yet.</td></tr>';});
</script></body></html>"""


def make_handler(store: SessionStore, mesh: dict[str, Any]):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body = WEB_DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "wavegnm-backend",
                        "gnm_vertices": mesh["num_vertices"],
                        "gnm_triangles": mesh["num_triangles"],
                    },
                )
                return
            if path == "/api/v1/gnm/spec":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "model": "google/gnm-v4-head",
                        "num_vertices": mesh["num_vertices"],
                        "num_triangles": mesh["num_triangles"],
                        "num_id_basis": mesh["num_id_basis"],
                        "num_expr_basis": mesh["num_expr_basis"],
                        "glr_landmarks": 729,
                        "openxr_blendshapes": 68,
                        "regions": ANATOMICAL_REGIONS,
                    },
                )
                return
            if path == "/api/v1/sessions":
                self._send_json(HTTPStatus.OK, {"sessions": store.list_recent()})
                return
            m = re.fullmatch(r"/api/v1/sessions/(\d+)/obj", path)
            if m:
                item = store.get(int(m.group(1)))
                if not item:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Session not found"})
                    return
                obj_bytes = export_session_obj(mesh, item).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="wavegnm_{item["id"]}.obj"')
                self.send_header("Content-Length", str(len(obj_bytes)))
                self.end_headers()
                self.wfile.write(obj_bytes)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/v1/sessions":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Payload size out of bounds"})
                return
            try:
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                clean = sanitize_session_payload(data)
                created = store.create(clean)
                self._send_json(HTTPStatus.CREATED, created)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return Handler


def main() -> None:
    host = os.getenv("WAVEGNM_HOST", "0.0.0.0")
    port = int(os.getenv("WAVEGNM_PORT", "8080"))
    mesh = load_gnm_header_and_mesh()
    store = SessionStore(DEFAULT_DB_PATH)
    srv = ThreadingHTTPServer((host, port), make_handler(store, mesh))
    print(f"WaveGNM Backend listening on http://{host}:{port} ({mesh['num_vertices']} GNM vertices)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
