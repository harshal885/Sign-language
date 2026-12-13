"""Run: python tests/test_api.py  (uses a temporary SQLite DB)"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from app import create_app

app = create_app(os.path.join(tempfile.mkdtemp(), "t.db")); c = app.test_client()
assert c.get("/api/health").json["status"] == "ok"
assert c.post("/api/history", json={"text": ""}).status_code == 400
assert c.post("/api/history", json={"text": "Force Energy"}).status_code == 201
h = c.get("/api/history").json; assert len(h) == 1 and h[0]["text"] == "Force Energy"
assert c.post("/api/samples", json={"label": "Atom", "vectors": [[0.0] * 62]}).status_code == 400
assert c.post("/api/samples", json={"label": "Atom", "category": "Chemistry", "vectors": [[0.1] * 63] * 3}).json["added"] == 3
s = c.get("/api/samples").json; assert len(s) == 3 and len(s[0]["vec"]) == 63
assert c.get("/api/stats").json == {"translations": 1, "samples": 3, "gestures": 1}
c.delete("/api/samples?label=Atom"); assert c.get("/api/samples").json == []
c.delete(f"/api/history/{h[0]['id']}"); assert c.get("/api/history").json == []
assert c.get("/").status_code == 200 and b"GestureType" in c.get("/").data
assert c.get("/app.js").status_code == 200 and c.get("/classifier.js").status_code == 200
print("API tests passed")
