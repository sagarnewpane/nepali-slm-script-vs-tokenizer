import { getSql, ensureSchema, emitMetric } from "./_db.js";

export default async function handler(req, res) {
  const startedAt = performance.now();
  res.setHeader("Cache-Control", "no-store");
  const sql = getSql();
  if (!sql) {
    return res.status(503).json({ error: "DATABASE_URL not configured", backend: "none" });
  }

  try {
    await ensureSchema(sql);

    if (req.method === "GET") {
      const raterId = String(req.query.rater_id || "").trim();
      if (!raterId) {
        return res.status(400).json({ error: "rater_id required" });
      }

      const rows = await sql`SELECT * FROM annotations_v2 WHERE rater_id = ${raterId}`;
      const ratings = {};
      let annotatorName = "";
      for (const r of rows) {
        if (r.annotator_name) annotatorName = r.annotator_name;
        ratings[r.item_id] = {
          prompt_id: r.prompt_id,
          fluency: r.fluency,
          correctness: r.correctness,
          tags: JSON.parse(r.tags || "[]"),
          note: r.note || "",
          duration_ms: r.duration_ms ?? null,
          card_order: r.card_order ?? null,
          updated_at: r.updated_at,
        };
      }
      emitMetric("eval.annotations_read", 1, { outcome: "success" });
      return res.status(200).json({
        rater_id: raterId,
        annotator_name: annotatorName,
        ratings,
        backend: "neon-postgres",
      });
    }

    if (req.method === "POST") {
      const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
      const records = Array.isArray(body.batch) ? body.batch : [body];
      const now = new Date().toISOString();
      let saved = 0;

      for (const rec of records) {
        const raterId = String(rec.rater_id || rec.pack_id || "").trim();
        const itemId = String(rec.item_id || "").trim();
        const promptId = String(rec.prompt_id || "").trim();
        const annotatorName = String(rec.annotator_name || "").trim() || "Anonymous";
        if (!raterId || !itemId || !promptId) continue;

        const fluency = rec.fluency ?? null;
        const correctness = rec.correctness ?? null;
        const tags = JSON.stringify(Array.isArray(rec.tags) ? rec.tags : []);
        const note = String(rec.note || "");
        const durationMs = typeof rec.duration_ms === "number" ? Math.round(rec.duration_ms) : null;
        const cardOrder = typeof rec.card_order === "number" ? Math.round(rec.card_order) : null;
        const updatedAt = rec.updated_at || now;

        await sql`
          INSERT INTO annotations_v2 (
            rater_id, item_id, prompt_id, annotator_name,
            fluency, correctness, tags, note, duration_ms, card_order, updated_at
          )
          VALUES (
            ${raterId}, ${itemId}, ${promptId}, ${annotatorName},
            ${fluency}, ${correctness}, ${tags}, ${note}, ${durationMs}, ${cardOrder}, ${updatedAt}
          )
          ON CONFLICT (rater_id, item_id) DO UPDATE SET
            annotator_name = EXCLUDED.annotator_name,
            fluency = EXCLUDED.fluency,
            correctness = EXCLUDED.correctness,
            tags = EXCLUDED.tags,
            note = EXCLUDED.note,
            duration_ms = COALESCE(EXCLUDED.duration_ms, annotations_v2.duration_ms),
            card_order = COALESCE(EXCLUDED.card_order, annotations_v2.card_order),
            updated_at = EXCLUDED.updated_at
        `;
        saved += 1;
      }

      emitMetric("eval.annotations_saved", saved, { outcome: "success", mode: Array.isArray(body.batch) ? "batch" : "single" });
      return res.status(200).json({ ok: true, saved, backend: "neon-postgres" });
    }

    return res.status(405).json({ error: "Method not allowed" });
  } catch (err) {
    emitMetric("eval.annotations_error", 1, { method: req.method || "unknown" });
    return res.status(500).json({ error: err?.message || "Internal server error" });
  } finally {
    emitMetric("eval.api_duration_ms", performance.now() - startedAt, { route: "annotations" });
  }
}
