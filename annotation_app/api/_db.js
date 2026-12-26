import { neon } from "@neondatabase/serverless";
import { metric } from "@vercel/functions";

let initialized = false;

export function getSql() {
  const url = process.env.DATABASE_URL || process.env.POSTGRES_URL;
  if (!url) return null;
  return neon(url);
}

export function emitMetric(name, value, tags = {}) {
  try {
    metric(name, value, tags);
  } catch {
    // Safe no-op outside Vercel Custom Metrics runtime
  }
}

export async function ensureSchema(sql) {
  if (initialized) return;
  await sql`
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
  `;
  await sql`
    CREATE TABLE IF NOT EXISTS passage_claims (
      prompt_id TEXT NOT NULL,
      rater_id TEXT NOT NULL,
      annotator_name TEXT NOT NULL,
      claimed_at TEXT NOT NULL,
      PRIMARY KEY (prompt_id, rater_id)
    )
  `;
  await sql`
    CREATE INDEX IF NOT EXISTS idx_ann_v2_prompt ON annotations_v2 (prompt_id, rater_id)
  `;
  initialized = true;
}
