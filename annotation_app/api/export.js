import { getSql, ensureSchema, emitMetric } from "./_db.js";

function toCsv(annotations) {
  const cols = [
    "rater_id",
    "annotator_name",
    "prompt_id",
    "item_id",
    "fluency",
    "correctness",
    "tags",
    "note",
    "duration_ms",
    "card_order",
    "updated_at",
  ];
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = [cols.join(",")];
  for (const r of annotations) {
    lines.push(
      [
        esc(r.rater_id),
        esc(r.annotator_name),
        esc(r.prompt_id),
        esc(r.item_id),
        esc(r.fluency),
        esc(r.correctness),
        esc((r.tags || []).join(";")),
        esc(r.note),
        esc(r.duration_ms),
        esc(r.card_order),
        esc(r.updated_at),
      ].join(",")
    );
  }
  return lines.join("\n");
}

export default async function handler(req, res) {
  const startedAt = performance.now();
  res.setHeader("Cache-Control", "no-store");
  const sql = getSql();
  if (!sql) {
    return res.status(503).json({ error: "DATABASE_URL not configured" });
  }

  try {
    await ensureSchema(sql);
    const raterId = String(req.query.rater_id || "").trim();
    const fmt = String(req.query.format || "json").toLowerCase();

    const rows = raterId
      ? await sql`SELECT * FROM annotations_v2 WHERE rater_id = ${raterId} ORDER BY prompt_id, item_id`
      : await sql`SELECT * FROM annotations_v2 ORDER BY rater_id, prompt_id, item_id`;

    const annotations = rows.map((r) => ({ ...r, tags: JSON.parse(r.tags || "[]") }));
    emitMetric("eval.export_requested", 1, { outcome: "success", format: fmt === "csv" ? "csv" : "json" });

    if (fmt === "csv") {
      res.setHeader("Content-Type", "text/csv; charset=utf-8");
      res.setHeader("Content-Disposition", `attachment; filename="nepali_slm_annotations_${raterId || "ALL"}.csv"`);
      return res.status(200).send(toCsv(annotations));
    }

    return res.status(200).json({
      exported_at: new Date().toISOString(),
      backend: "neon-postgres",
      schema: "v2_dynamic_pool",
      rater_id: raterId || "ALL",
      count: annotations.length,
      annotations,
    });
  } catch (err) {
    emitMetric("eval.export_requested", 1, { outcome: "error" });
    return res.status(500).json({ error: err?.message || "Export failed" });
  } finally {
    emitMetric("eval.api_duration_ms", performance.now() - startedAt, { route: "export" });
  }
}
