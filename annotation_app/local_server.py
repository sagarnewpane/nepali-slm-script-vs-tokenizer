"""
Local development server for Nepali SLM Blind Evaluation Bench (v2 — Dynamic Any-N Pool).
Serves static frontend files + real SQLite-backed REST API (/api/annotations, /api/claim, /api/stats, /api/export).
Exact contract parity with Vercel Neon Postgres API in /api/*.js.
"""
import json
import os
import sqlite3
import statistics
import urllib.parse
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "local_annotations.db"
CLAIM_TTL_SECONDS = 30 * 60  # 30-min soft lease


def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS annotations_v2 (
            rater_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            prompt_id TEXT NOT NULL,
            annotator_name TEXT NOT NULL,
            fluency INTEGER,
            correctness INTEGER,
            tags TEXT NOT NULL DEFAULT '[]',
            note TEXT NOT NULL DEFAULT '',
            duration_ms INTEGER,
            card_order INTEGER,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (rater_id, item_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS passage_claims (
            prompt_id TEXT NOT NULL,
            rater_id TEXT NOT NULL,
            annotator_name TEXT NOT NULL,
            claimed_at TEXT NOT NULL,
            PRIMARY KEY (prompt_id, rater_id)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ann_v2_prompt ON annotations_v2 (prompt_id, rater_id)"
    )
    conn.commit()
    return conn


def _parse_iso(ts: str) -> float:
    if not ts:
        return 0.0
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def _to_csv(annotations):
    cols = [
        "rater_id", "annotator_name", "prompt_id", "item_id",
        "fluency", "correctness", "tags", "note",
        "duration_ms", "card_order", "updated_at",
    ]
    def esc(v):
        return '"' + str("" if v is None else v).replace('"', '""') + '"'
    lines = [",".join(cols)]
    for r in annotations:
        lines.append(",".join([
            esc(r.get("rater_id")),
            esc(r.get("annotator_name")),
            esc(r.get("prompt_id")),
            esc(r.get("item_id")),
            esc(r.get("fluency")),
            esc(r.get("correctness")),
            esc(";".join(r.get("tags") or [])),
            esc(r.get("note")),
            esc(r.get("duration_ms")),
            esc(r.get("card_order")),
            esc(r.get("updated_at")),
        ]))
    return "\n".join(lines)


class EvalHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(APP_DIR), **kwargs)

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/api/health":
            self._send_json({"ok": True, "backend": "sqlite-local", "db": DB_PATH.name})
            return

        if parsed.path == "/api/stats":
            conn = get_db()
            by_pr = conn.execute(
                """
                SELECT prompt_id, rater_id,
                       MAX(annotator_name) AS annotator_name,
                       SUM(CASE WHEN fluency IS NOT NULL AND correctness IS NOT NULL THEN 1 ELSE 0 END) AS completed_items,
                       COUNT(*) AS touched_items,
                       MAX(updated_at) AS last_updated
                FROM annotations_v2
                GROUP BY prompt_id, rater_id
                """
            ).fetchall()
            rater_rows = conn.execute(
                """
                SELECT rater_id,
                       MAX(annotator_name) AS annotator_name,
                       SUM(CASE WHEN fluency IS NOT NULL AND correctness IS NOT NULL THEN 1 ELSE 0 END) AS completed_items,
                       COUNT(*) AS touched_items,
                       MAX(updated_at) AS last_updated
                FROM annotations_v2
                GROUP BY rater_id
                ORDER BY completed_items DESC, last_updated DESC
                """
            ).fetchall()
            dur_rows = conn.execute(
                "SELECT rater_id, duration_ms FROM annotations_v2 WHERE duration_ms IS NOT NULL AND duration_ms > 0 AND duration_ms < 600000"
            ).fetchall()
            claims = conn.execute("SELECT prompt_id, rater_id, annotator_name, claimed_at FROM passage_claims").fetchall()
            conn.close()

            passages = {}
            def ensure_p(pid):
                if pid not in passages:
                    passages[pid] = {"completed_raters": [], "in_progress_raters": [], "active_claims": []}
                return passages[pid]

            rater_done_p = {}
            for r in by_pr:
                p = ensure_p(r["prompt_id"])
                if r["completed_items"] >= 18:
                    p["completed_raters"].append(r["rater_id"])
                    rater_done_p[r["rater_id"]] = rater_done_p.get(r["rater_id"], 0) + 1
                elif r["touched_items"] > 0:
                    p["in_progress_raters"].append(r["rater_id"])

            now_ts = datetime.now(timezone.utc).timestamp()
            for c in claims:
                if now_ts - _parse_iso(c["claimed_at"]) <= CLAIM_TTL_SECONDS:
                    p = ensure_p(c["prompt_id"])
                    if c["rater_id"] not in p["completed_raters"] and c["rater_id"] not in p["active_claims"]:
                        p["active_claims"].append(c["rater_id"])

            durs_by_r = {}
            for dr in dur_rows:
                durs_by_r.setdefault(dr["rater_id"], []).append(int(dr["duration_ms"]))

            raters = []
            for r in rater_rows:
                ds = durs_by_r.get(r["rater_id"]) or []
                raters.append({
                    "rater_id": r["rater_id"],
                    "annotator_name": r["annotator_name"],
                    "completed_items": int(r["completed_items"] or 0),
                    "completed_passages": rater_done_p.get(r["rater_id"], 0),
                    "median_duration_ms": round(statistics.median(ds)) if ds else None,
                    "last_updated": r["last_updated"],
                })

            self._send_json({
                "backend": "sqlite-local",
                "passages": passages,
                "raters": raters,
                "totals": {
                    "total_ratings": sum(x["completed_items"] for x in raters),
                    "unique_raters": len(raters),
                },
            })
            return

        if parsed.path == "/api/annotations":
            rater_id = (qs.get("rater_id") or qs.get("pack_id") or [""])[0].strip()
            if not rater_id:
                self._send_json({"error": "rater_id required"}, 400)
                return
            conn = get_db()
            rows = conn.execute(
                "SELECT * FROM annotations_v2 WHERE rater_id = ?", (rater_id,)
            ).fetchall()
            conn.close()
            ratings = {}
            annotator_name = ""
            for r in rows:
                if r["annotator_name"]:
                    annotator_name = r["annotator_name"]
                ratings[r["item_id"]] = {
                    "prompt_id": r["prompt_id"],
                    "fluency": r["fluency"],
                    "correctness": r["correctness"],
                    "tags": json.loads(r["tags"] or "[]"),
                    "note": r["note"] or "",
                    "duration_ms": r["duration_ms"],
                    "card_order": r["card_order"],
                    "updated_at": r["updated_at"],
                }
            self._send_json({
                "rater_id": rater_id,
                "annotator_name": annotator_name,
                "ratings": ratings,
                "backend": "sqlite-local",
            })
            return

        if parsed.path == "/api/export":
            rater_id = (qs.get("rater_id") or [""])[0].strip()
            fmt = (qs.get("format") or ["json"])[0].lower()
            conn = get_db()
            if rater_id:
                rows = conn.execute(
                    "SELECT * FROM annotations_v2 WHERE rater_id = ? ORDER BY prompt_id, item_id", (rater_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM annotations_v2 ORDER BY rater_id, prompt_id, item_id"
                ).fetchall()
            conn.close()
            out = []
            for r in rows:
                d = dict(r)
                d["tags"] = json.loads(d["tags"] or "[]")
                out.append(d)
            if fmt == "csv":
                raw = _to_csv(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="nepali_slm_annotations_{rater_id or "ALL"}.csv"')
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json({
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "backend": "sqlite-local",
                "schema": "v2_dynamic_pool",
                "rater_id": rater_id or "ALL",
                "count": len(out),
                "annotations": out,
            })
            return

        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        try:
            data = json.loads(body) if body else {}
        except Exception as e:
            self._send_json({"error": f"Invalid JSON: {e}"}, 400)
            return

        now = datetime.now(timezone.utc).isoformat()

        if parsed.path == "/api/claim":
            prompt_id = str(data.get("prompt_id") or "").strip()
            rater_id = str(data.get("rater_id") or "").strip()
            annotator_name = str(data.get("annotator_name") or "").strip() or "Anonymous"
            if not prompt_id or not rater_id:
                self._send_json({"error": "prompt_id and rater_id required"}, 400)
                return
            conn = get_db()
            conn.execute(
                """
                INSERT INTO passage_claims (prompt_id, rater_id, annotator_name, claimed_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(prompt_id, rater_id) DO UPDATE SET
                    annotator_name=excluded.annotator_name,
                    claimed_at=excluded.claimed_at
                """,
                (prompt_id, rater_id, annotator_name, now),
            )
            conn.commit()
            conn.close()
            self._send_json({"ok": True, "prompt_id": prompt_id, "claimed_at": now})
            return

        if parsed.path != "/api/annotations":
            self._send_json({"error": "Not found"}, 404)
            return

        records = data.get("batch") if isinstance(data.get("batch"), list) else [data]
        conn = get_db()
        saved = 0
        for rec in records:
            rater_id = str(rec.get("rater_id") or rec.get("pack_id") or "").strip()
            item_id = str(rec.get("item_id") or "").strip()
            prompt_id = str(rec.get("prompt_id") or "").strip()
            annotator_name = str(rec.get("annotator_name") or "").strip() or "Anonymous"
            if not rater_id or not item_id or not prompt_id:
                continue
            fluency = rec.get("fluency")
            correctness = rec.get("correctness")
            tags = json.dumps(rec.get("tags") or [], ensure_ascii=False)
            note = str(rec.get("note") or "")
            duration_ms = int(round(rec["duration_ms"])) if isinstance(rec.get("duration_ms"), (int, float)) else None
            card_order = int(round(rec["card_order"])) if isinstance(rec.get("card_order"), (int, float)) else None
            updated_at = rec.get("updated_at") or now
            conn.execute(
                """
                INSERT INTO annotations_v2 (
                    rater_id, item_id, prompt_id, annotator_name,
                    fluency, correctness, tags, note, duration_ms, card_order, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rater_id, item_id) DO UPDATE SET
                    annotator_name=excluded.annotator_name,
                    fluency=excluded.fluency,
                    correctness=excluded.correctness,
                    tags=excluded.tags,
                    note=excluded.note,
                    duration_ms=COALESCE(excluded.duration_ms, annotations_v2.duration_ms),
                    card_order=COALESCE(excluded.card_order, annotations_v2.card_order),
                    updated_at=excluded.updated_at
                """,
                (rater_id, item_id, prompt_id, annotator_name, fluency, correctness, tags, note, duration_ms, card_order, updated_at),
            )
            saved += 1
        conn.commit()
        conn.close()
        self._send_json({"ok": True, "saved": saved, "backend": "sqlite-local"})

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    get_db().close()
    port = int(os.environ.get("PORT", "8765"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), EvalHandler)
    print(f"Serving Nepali SLM Eval Bench v2 + SQLite ({DB_PATH.name}) at http://localhost:{port}/", flush=True)
    srv.serve_forever()
