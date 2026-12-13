"""GestureType backend: Flask REST API + SQLite. Serves the frontend too.
Run:  python app.py            (http://localhost:5000)
      python app.py --https    (self-signed HTTPS, needed to use the camera from a phone on your LAN)
"""
import json, os, sqlite3, sys
from datetime import datetime, timezone
from flask import Flask, g, jsonify, request, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
FRONT = os.path.abspath(os.path.join(BASE, "..", "frontend"))
FEATURE_DIM = 63  # 21 landmarks x (x, y, z)

SCHEMA = """
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS samples(id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL, category TEXT,
                                   vec TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_samples_label ON samples(label);
"""

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def create_app(db_path=None):
    app = Flask(__name__, static_folder=None)
    app.config["DB"] = db_path or os.environ.get("GT_DB", os.path.join(BASE, "gesturetype.db"))
    with sqlite3.connect(app.config["DB"]) as c:
        c.executescript(SCHEMA)

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB"])
            g.db.row_factory = sqlite3.Row
        return g.db

    @app.teardown_appcontext
    def close(_):
        c = g.pop("db", None)
        if c: c.close()

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", feature_dim=FEATURE_DIM)

    @app.get("/api/history")
    def hist_list():
        rows = db().execute("SELECT id,text,created_at FROM history ORDER BY id DESC").fetchall()
        return jsonify([dict(r) for r in rows])

    @app.post("/api/history")
    def hist_add():
        text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
        if not text or len(text) > 5000:
            return jsonify(error="text required (max 5000 chars)"), 400
        cur = db().execute("INSERT INTO history(text,created_at) VALUES(?,?)", (text, now()))
        db().commit()
        return jsonify(id=cur.lastrowid, text=text), 201

    @app.delete("/api/history/<int:hid>")
    def hist_del(hid):
        db().execute("DELETE FROM history WHERE id=?", (hid,)); db().commit()
        return jsonify(ok=True)

    @app.delete("/api/history")
    def hist_clear():
        db().execute("DELETE FROM history"); db().commit()
        return jsonify(ok=True)

    @app.get("/api/samples")
    def samples_list():
        rows = db().execute("SELECT label,category,vec FROM samples").fetchall()
        return jsonify([{"label": r["label"], "category": r["category"], "vec": json.loads(r["vec"])} for r in rows])

    @app.post("/api/samples")
    def samples_add():
        b = request.get_json(silent=True) or {}
        label, vecs = str(b.get("label", "")).strip(), b.get("vectors")
        if not label or len(label) > 40 or not isinstance(vecs, list) or not (0 < len(vecs) <= 500):
            return jsonify(error="label and 1-500 vectors required"), 400
        for v in vecs:
            if not (isinstance(v, list) and len(v) == FEATURE_DIM and all(isinstance(x, (int, float)) for x in v)):
                return jsonify(error=f"each vector must be {FEATURE_DIM} numbers"), 400
        t = now()
        db().executemany("INSERT INTO samples(label,category,vec,created_at) VALUES(?,?,?,?)",
                         [(label, b.get("category"), json.dumps(v), t) for v in vecs])
        db().commit()
        return jsonify(added=len(vecs)), 201

    @app.delete("/api/samples")
    def samples_del():
        label = request.args.get("label")
        if label: db().execute("DELETE FROM samples WHERE label=?", (label,))
        else: db().execute("DELETE FROM samples")
        db().commit()
        return jsonify(ok=True)

    @app.get("/api/stats")
    def stats():
        q = lambda s: db().execute(s).fetchone()[0]
        return jsonify(translations=q("SELECT COUNT(*) FROM history"), samples=q("SELECT COUNT(*) FROM samples"),
                       gestures=q("SELECT COUNT(DISTINCT label) FROM samples"))

    @app.get("/")
    def index():
        return send_from_directory(FRONT, "index.html")

    @app.get("/<path:p>")
    def static_files(p):
        return send_from_directory(FRONT, p)

    return app

if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    if "--https" in sys.argv:
        app.run(host="0.0.0.0", port=port, ssl_context="adhoc")  # needs: pip install cryptography
    else:
        app.run(host="0.0.0.0", port=port, debug=False)
