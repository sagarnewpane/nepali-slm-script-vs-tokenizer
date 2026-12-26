import { getSql, ensureSchema, emitMetric } from "./_db.js";

export default async function handler(req, res) {
  const startedAt = performance.now();
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed" });
  }
  const sql = getSql();
  if (!sql) {
    return res.status(200).json({ ok: false, backend: "local-only" });
  }

  try {
    await ensureSchema(sql);
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    const promptId = String(body.prompt_id || "").trim();
    const raterId = String(body.rater_id || "").trim();
    const annotatorName = String(body.annotator_name || "").trim() || "Anonymous";
    if (!promptId || !raterId) {
      return res.status(400).json({ error: "prompt_id and rater_id required" });
    }
    const now = new Date().toISOString();
    await sql`
      INSERT INTO passage_claims (prompt_id, rater_id, annotator_name, claimed_at)
      VALUES (${promptId}, ${raterId}, ${annotatorName}, ${now})
      ON CONFLICT (prompt_id, rater_id) DO UPDATE SET
        annotator_name = EXCLUDED.annotator_name,
        claimed_at = EXCLUDED.claimed_at
    `;
    emitMetric("eval.passage_claimed", 1, { outcome: "success" });
    return res.status(200).json({ ok: true, prompt_id: promptId, claimed_at: now });
  } catch (err) {
    emitMetric("eval.passage_claimed", 1, { outcome: "error" });
    return res.status(500).json({ error: err?.message || "Claim failed" });
  } finally {
    emitMetric("eval.api_duration_ms", performance.now() - startedAt, { route: "claim" });
  }
}
