import { getSql, ensureSchema, emitMetric } from "./_db.js";

const CLAIM_TTL_MS = 30 * 60 * 1000; // 30-min soft lease to avoid simultaneous duplicate assignment

export default async function handler(req, res) {
  const startedAt = performance.now();
  res.setHeader("Cache-Control", "no-store");
  const sql = getSql();
  if (!sql) {
    return res.status(200).json({
      backend: "local-only",
      passages: {},
      raters: [],
      totals: { total_ratings: 0, unique_raters: 0 },
    });
  }

  try {
    await ensureSchema(sql);

    const byPassageRater = await sql`
      SELECT prompt_id,
             rater_id,
             MAX(annotator_name) AS annotator_name,
             SUM(CASE WHEN fluency IS NOT NULL AND correctness IS NOT NULL THEN 1 ELSE 0 END)::int AS completed_items,
             COUNT(*)::int AS touched_items,
             MAX(updated_at) AS last_updated
      FROM annotations_v2
      GROUP BY prompt_id, rater_id
    `;

    const raterRows = await sql`
      SELECT rater_id,
             MAX(annotator_name) AS annotator_name,
             SUM(CASE WHEN fluency IS NOT NULL AND correctness IS NOT NULL THEN 1 ELSE 0 END)::int AS completed_items,
             COUNT(*)::int AS touched_items,
             PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY duration_ms) FILTER (WHERE duration_ms IS NOT NULL AND duration_ms > 0 AND duration_ms < 600000) AS median_duration_ms,
             MAX(updated_at) AS last_updated
      FROM annotations_v2
      GROUP BY rater_id
      ORDER BY completed_items DESC, last_updated DESC
    `;

    const claimRows = await sql`
      SELECT prompt_id, rater_id, annotator_name, claimed_at
      FROM passage_claims
    `;

    const passages = {};
    const ensureP = (pid) => {
      if (!passages[pid]) {
        passages[pid] = { completed_raters: [], in_progress_raters: [], active_claims: [] };
      }
      return passages[pid];
    };

    const raterCompletePassages = {};
    for (const r of byPassageRater) {
      const p = ensureP(r.prompt_id);
      if (r.completed_items >= 18) {
        p.completed_raters.push(r.rater_id);
        raterCompletePassages[r.rater_id] = (raterCompletePassages[r.rater_id] || 0) + 1;
      } else if (r.touched_items > 0) {
        p.in_progress_raters.push(r.rater_id);
      }
    }

    const cutoff = Date.now() - CLAIM_TTL_MS;
    for (const c of claimRows) {
      const ts = Date.parse(c.claimed_at || "");
      if (!Number.isNaN(ts) && ts >= cutoff) {
        const p = ensureP(c.prompt_id);
        if (!p.completed_raters.includes(c.rater_id) && !p.active_claims.includes(c.rater_id)) {
          p.active_claims.push(c.rater_id);
        }
      }
    }

    const raters = raterRows.map((r) => ({
      rater_id: r.rater_id,
      annotator_name: r.annotator_name,
      completed_items: Number(r.completed_items || 0),
      completed_passages: raterCompletePassages[r.rater_id] || 0,
      median_duration_ms: r.median_duration_ms != null ? Math.round(Number(r.median_duration_ms)) : null,
      last_updated: r.last_updated,
    }));

    const totalRatings = raters.reduce((acc, r) => acc + r.completed_items, 0);

    emitMetric("eval.stats_fetched", 1, { outcome: "success" });
    return res.status(200).json({
      backend: "neon-postgres",
      passages,
      raters,
      totals: {
        total_ratings: totalRatings,
        unique_raters: raters.length,
      },
    });
  } catch (err) {
    emitMetric("eval.stats_fetched", 1, { outcome: "error" });
    return res.status(500).json({ error: err?.message || "Stats failed" });
  } finally {
    emitMetric("eval.api_duration_ms", performance.now() - startedAt, { route: "stats" });
  }
}
