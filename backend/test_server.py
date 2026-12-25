import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from backend.server import SessionStore, load_gnm_header_and_mesh, make_handler


class WaveGnmBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = SessionStore(Path(cls.tmp.name) / "test.db")
        cls.mesh = load_gnm_header_and_mesh()
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.store, cls.mesh))
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.tmp.cleanup()

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def test_health_and_gnm_spec(self) -> None:
        with urllib.request.urlopen(self._url("/health")) as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(body["gnm_vertices"], 17821)
            self.assertEqual(body["gnm_triangles"], 35324)

        with urllib.request.urlopen(self._url("/api/v1/gnm/spec")) as resp:
            spec = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(spec["glr_landmarks"], 729)
            self.assertEqual(spec["openxr_blendshapes"], 68)

    def test_create_session_clamps_and_exports_obj(self) -> None:
        payload = json.dumps(
            {
                "label": "Sallu Live!<script>",
                "source": "live_camera",
                "identity": {"faceWidth": 9.9, "jawWidth": -0.3},
                "expression": {"jawOpen": 0.75, "tongueOut": -5.0},
                "pose": {"yawDeg": 15.0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self._url("/api/v1/sessions"),
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 201)
            created = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(created["identity"]["faceWidth"], 1.0)
            self.assertEqual(created["expression"]["tongueOut"], 0.0)
            self.assertNotIn("<", created["label"])
            sid = created["id"]

        with urllib.request.urlopen(self._url(f"/api/v1/sessions/{sid}/obj")) as resp:
            obj_text = resp.read().decode("utf-8")
            self.assertIn("WaveGNM Backend OBJ Export (vertices=17821", obj_text)
            self.assertIn("\nf ", obj_text)

    def test_rejects_invalid_json(self) -> None:
        req = urllib.request.Request(
            self._url("/api/v1/sessions"),
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
