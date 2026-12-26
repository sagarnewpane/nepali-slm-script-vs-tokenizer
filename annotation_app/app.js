/* =========================================================================
   Nepali Blind Eval v2 — Adaptive Any-N Queue + Reading & Proofing Studio
   - Works seamlessly for ANY number of annotators (N = 1, 2, 5, 15, 30...)
   - Zero pack collisions: keyed strictly by unique rater_id (NAME-XXXX)
   - Smart scheduler: 1st passage builds Anchor IRR overlap; subsequent passages
     maximize 40-passage coverage first, then balanced 2x/3x overlap, avoiding
     simultaneously claimed passages via 30-min soft leases.
   - Local dev: SQLite (/api/*) · Vercel prod: Neon Postgres (/api/*)
   ========================================================================= */

const PROFILE_KEY = "nepali_slm_active_profile_v3";
const RATINGS_PREFIX = "nepali_slm_ratings_v3__";
const PREFS_KEY = "nepali_slm_eval_prefs_v3";

const state = {
  dataset: null,
  passageList: [],        // [{ prompt_id, index, is_anchor, passage, question, reference_answer }]
  itemsByPrompt: {},      // { prompt_id: [item_id, ...] } (18 items per passage)
  dbBackend: "checking",
  dbStats: { passages: {}, raters: [], totals: { total_ratings: 0, unique_raters: 0 } },

  // Active rater identity (never overwrites anyone else!)
  raterId: "",
  annotatorName: "",
  ratings: {},            // { item_id: { prompt_id, fluency, correctness, tags, note, duration_ms, card_order, updated_at } }

  // Current desk view state
  activePromptId: null,
  activeItemOrder: [],    // 18 item_ids deterministically shuffled for (raterId, activePromptId)
  itemIdx: 0,
  showingBreak: false,
  cardShownAt: 0,

  // Reading / UI state
  entryMode: "new",       // "new" | "resume"
  refVisible: true,
  passageVisible: true,
  drawerOpen: false,
  prefs: { theme: "light", neScale: 1, autoNext: false },
};

const $ = (id) => document.getElementById(id);

/* ---------- PURE UTILITIES ---------- */
function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fnv1a(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function generateResumeCode(name) {
  const clean = String(name || "RATER")
    .trim()
    .split(/\s+/)[0]
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, "")
    .slice(0, 8) || "RATER";
  const alphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ";
  let suffix = "";
  const arr = new Uint8Array(4);
  if (window.crypto && window.crypto.getRandomValues) {
    window.crypto.getRandomValues(arr);
  } else {
    for (let i = 0; i < 4; i++) arr[i] = Math.floor(Math.random() * 256);
  }
  for (let i = 0; i < 4; i++) suffix += alphabet[arr[i] % alphabet.length];
  return `${clean}-${suffix}`;
}

function normalizeCode(raw) {
  return String(raw || "").trim().toUpperCase().replace(/\s+/g, "");
}

function getOrderedItemsForPassage(raterId, promptId) {
  const base = (state.itemsByPrompt[promptId] || []).slice();
  const rand = mulberry32(fnv1a(`${raterId}::${promptId}`));
  for (let i = base.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [base[i], base[j]] = [base[j], base[i]];
  }
  return base;
}

function isComplete(r) {
  return Boolean(r && typeof r.fluency === "number" && typeof r.correctness === "number");
}

function isPartial(r) {
  return Boolean(r && !isComplete(r) && (typeof r.fluency === "number" || typeof r.correctness === "number"));
}

function countWords(text) {
  const t = String(text || "").trim();
  return t ? t.split(/\s+/).length : 0;
}

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => { el.hidden = true; }, 2600);
}

async function copyToClipboard(text, okMsg = "Resume Code copied!") {
  try {
    await navigator.clipboard.writeText(text);
    showToast(okMsg);
  } catch {
    showToast(`Code: ${text}`);
  }
}

function setSyncStatus(mode, text) {
  const badge = $("syncBadge");
  badge.className = "sync-badge " + mode;
  $("syncText").textContent = text;
}

/* ---------- PREFERENCES & LOCAL PERSISTENCE ---------- */
function loadPrefs() {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (raw) state.prefs = { ...state.prefs, ...JSON.parse(raw) };
  } catch {}
  applyPrefs();
}

function savePrefs() {
  try { localStorage.setItem(PREFS_KEY, JSON.stringify(state.prefs)); } catch {}
  applyPrefs();
}

function applyPrefs() {
  document.documentElement.setAttribute("data-theme", state.prefs.theme);
  document.documentElement.style.setProperty("--ne-scale", String(state.prefs.neScale));
  $("btnTheme").textContent = state.prefs.theme === "dark" ? "☀" : "☾";
  $("chkAutoNext").checked = Boolean(state.prefs.autoNext);
}

function loadSavedProfile() {
  try {
    const raw = localStorage.getItem(PROFILE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch { return null; }
}

function saveActiveProfile() {
  if (!state.raterId) return;
  try {
    localStorage.setItem(PROFILE_KEY, JSON.stringify({
      rater_id: state.raterId,
      annotator_name: state.annotatorName,
      last_prompt_id: state.activePromptId,
      updated_at: new Date().toISOString(),
    }));
  } catch {}
}

function loadLocalRatings(raterId) {
  try {
    const raw = localStorage.getItem(`${RATINGS_PREFIX}${raterId}`);
    return raw ? JSON.parse(raw) : {};
  } catch { return {}; }
}

function saveLocalRatings() {
  if (!state.raterId) return;
  try {
    localStorage.setItem(`${RATINGS_PREFIX}${state.raterId}`, JSON.stringify(state.ratings));
  } catch {}
  saveActiveProfile();
}

/* ---------- DATASET INDEXING ---------- */
function indexDataset(raw) {
  state.dataset = raw;
  const byPrompt = {};
  for (const [iid, item] of Object.entries(raw.items || {})) {
    const pid = item.prompt_id;
    if (!byPrompt[pid]) byPrompt[pid] = [];
    byPrompt[pid].push(iid);
  }
  for (const pid of Object.keys(byPrompt)) {
    byPrompt[pid].sort();
  }
  state.itemsByPrompt = byPrompt;

  const pids = Object.keys(raw.passages || {}).sort();
  state.passageList = pids.map((pid, idx) => ({
    prompt_id: pid,
    index: idx + 1,
    ...raw.passages[pid],
  }));
}

function getPassageObj(promptId) {
  return state.passageList.find((p) => p.prompt_id === promptId) || null;
}

/* ---------- RATER PROGRESS & ADAPTIVE ANY-N SCHEDULER ---------- */
function getPassageProgress(promptId, ratingsObj = state.ratings) {
  const ids = state.itemsByPrompt[promptId] || [];
  let done = 0;
  for (const iid of ids) {
    if (isComplete(ratingsObj[iid])) done += 1;
  }
  return { done, total: ids.length, complete: ids.length > 0 && done === ids.length };
}

function getRaterSummary(ratingsObj = state.ratings) {
  let completedPassages = 0;
  let completedAnchors = 0;
  let completedCards = 0;
  let inProgressPromptId = null;

  for (const p of state.passageList) {
    const pr = getPassageProgress(p.prompt_id, ratingsObj);
    completedCards += pr.done;
    if (pr.complete) {
      completedPassages += 1;
      if (p.is_anchor) completedAnchors += 1;
    } else if (pr.done > 0 && !inProgressPromptId) {
      inProgressPromptId = p.prompt_id;
    }
  }
  return { completedPassages, completedAnchors, completedCards, inProgressPromptId };
}

function getGlobalCoverageSummary() {
  const pStats = state.dbStats.passages || {};
  let cov1 = 0, cov2 = 0, anchorCov2 = 0, anchorCov3 = 0;
  let minCoreCov = Infinity, minAnchorCov = Infinity;

  for (const p of state.passageList) {
    const st = pStats[p.prompt_id];
    const c = st ? (st.completed_raters || []).length : 0;
    if (c >= 1) cov1 += 1;
    if (c >= 2) cov2 += 1;
    if (p.is_anchor) {
      if (c >= 2) anchorCov2 += 1;
      if (c >= 3) anchorCov3 += 1;
      if (c < minAnchorCov) minAnchorCov = c;
    } else {
      if (c < minCoreCov) minCoreCov = c;
    }
  }
  if (!Number.isFinite(minCoreCov)) minCoreCov = 0;
  if (!Number.isFinite(minAnchorCov)) minAnchorCov = 0;
  return { cov1, cov2, anchorCov2, anchorCov3, minCoreCov, minAnchorCov, totalPassages: state.passageList.length };
}

/**
 * Scientifically optimal passage selection for ANY unknown number of annotators N:
 * 0. Always resume an unfinished passage this rater already started.
 * 1. If this rater hasn't rated any Anchor Passage yet (and anchors don't yet all have 3+ raters
 *    while core passages remain uncovered), assign the least-covered Anchor Passage first so even
 *    short 1–2 passage volunteers contribute direct Krippendorff's alpha IRR overlap.
 * 2. Otherwise, pick the uncompleted passage with the FEWEST completed raters overall, breaking ties
 *    by FEWEST active claims by other live raters (collision avoidance), then anchor priority, then
 *    a deterministic per-rater hash.
 */
function pickOptimalPassage(excludePromptId = null) {
  const rSum = getRaterSummary();
  if (rSum.inProgressPromptId && rSum.inProgressPromptId !== excludePromptId) {
    return rSum.inProgressPromptId;
  }

  const pStats = state.dbStats.passages || {};
  const gCov = getGlobalCoverageSummary();
  const candidates = state.passageList.filter((p) => {
    if (excludePromptId && p.prompt_id === excludePromptId) return false;
    return !getPassageProgress(p.prompt_id).complete;
  });
  if (candidates.length === 0) return null;

  const scoreCandidate = (p) => {
    const st = pStats[p.prompt_id] || {};
    const compOther = (st.completed_raters || []).filter((id) => id !== state.raterId).length;
    const activeOther = (st.active_claims || []).filter((id) => id !== state.raterId).length;
    const inProgOther = (st.in_progress_raters || []).filter((id) => id !== state.raterId).length;
    const liveOther = Math.max(activeOther, inProgOther);
    const tie = fnv1a(`${state.raterId}::${p.prompt_id}`);
    return { compOther, liveOther, isAnchor: p.is_anchor ? 0 : 1, tie };
  };

  // Phase 1: Ensure every new rater's first passage contributes to Anchor IRR overlap (up to 3x/anchor)
  const anchorCandidates = candidates.filter((p) => p.is_anchor);
  if (rSum.completedAnchors === 0 && anchorCandidates.length > 0 && (gCov.minAnchorCov < 3 || gCov.minCoreCov > 0)) {
    anchorCandidates.sort((a, b) => {
      const sa = scoreCandidate(a), sb = scoreCandidate(b);
      if (sa.compOther !== sb.compOther) return sa.compOther - sb.compOther;
      if (sa.liveOther !== sb.liveOther) return sa.liveOther - sb.liveOther;
      return sa.tie - sb.tie;
    });
    return anchorCandidates[0].prompt_id;
  }

  // Phase 2: Maximize full 40-passage coverage first (0 -> 1 -> 2 -> 3+), avoiding live collisions
  candidates.sort((a, b) => {
    const sa = scoreCandidate(a), sb = scoreCandidate(b);
    if (sa.compOther !== sb.compOther) return sa.compOther - sb.compOther;
    if (sa.liveOther !== sb.liveOther) return sa.liveOther - sb.liveOther;
    if (sa.isAnchor !== sb.isAnchor) return sa.isAnchor - sb.isAnchor;
    return sa.tie - sb.tie;
  });
  return candidates[0].prompt_id;
}

/* ---------- API SYNC ---------- */
async function fetchDbStats() {
  try {
    const res = await fetch("/api/stats", { cache: "no-store" });
    if (!res.ok) throw new Error("stats unavailable");
    const data = await res.json();
    state.dbBackend = data.backend || "db";
    state.dbStats = {
      passages: data.passages || {},
      raters: data.raters || [],
      totals: data.totals || { total_ratings: 0, unique_raters: 0 },
    };

    const pill = $("landingDbStatus");
    pill.classList.remove("offline");
    if (state.dbBackend === "sqlite-local") {
      pill.textContent = "● Connected to local SQLite DB";
    } else if (state.dbBackend === "neon-postgres") {
      pill.textContent = "● Connected to Cloud Postgres DB";
    } else {
      pill.textContent = "● Offline local-save mode";
      pill.classList.add("offline");
    }
  } catch {
    state.dbBackend = "local-only";
    const pill = $("landingDbStatus");
    pill.textContent = "● Offline local-save mode (export JSON to back up)";
    pill.classList.add("offline");
  }
  updateLandingCoverageBadge();
}

function updateLandingCoverageBadge() {
  const pill = $("landingCoveragePill");
  if (!state.passageList.length) return;
  const g = getGlobalCoverageSummary();
  const nRaters = (state.dbStats.raters || []).length;
  pill.hidden = false;
  pill.textContent = `${g.cov1}/${g.totalPassages} passages covered · ${nRaters} ${nRaters === 1 ? "rater" : "raters"}`;
}

async function loadRaterRatingsFromDb(raterId) {
  const local = loadLocalRatings(raterId);
  const merged = { ...local };
  let dbName = "";
  let foundInDb = false;

  if (state.dbBackend !== "local-only") {
    try {
      const res = await fetch(`/api/annotations?rater_id=${encodeURIComponent(raterId)}`, { cache: "no-store" });
      if (res.ok) {
        const data = await res.json();
        state.dbBackend = data.backend || state.dbBackend;
        dbName = data.annotator_name || "";
        const dbRatings = data.ratings || {};
        const keys = Object.keys(dbRatings);
        if (keys.length > 0 || dbName) foundInDb = true;
        for (const [iid, rec] of Object.entries(dbRatings)) {
          const loc = merged[iid];
          if (!loc || (rec.updated_at && (!loc.updated_at || rec.updated_at >= loc.updated_at))) {
            merged[iid] = rec;
          }
        }
        setSyncStatus("ok", state.dbBackend === "sqlite-local" ? "Saved to SQLite" : "Saved to DB");
      } else {
        setSyncStatus("offline", "Saved locally");
      }
    } catch {
      setSyncStatus("offline", "Saved locally");
    }
  } else {
    setSyncStatus("offline", "Saved locally");
  }
  return { ratings: merged, dbName, foundInDb };
}

async function claimPassage(promptId) {
  if (!promptId || !state.raterId || state.dbBackend === "local-only") return;
  try {
    await fetch("/api/claim", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt_id: promptId,
        rater_id: state.raterId,
        annotator_name: state.annotatorName,
      }),
    });
  } catch {}
}

async function pushRatingToDb(itemId, promptId, ratingObj) {
  saveLocalRatings();
  if (state.dbBackend === "local-only") {
    setSyncStatus("offline", "Saved locally");
    return;
  }
  setSyncStatus("saving", "Saving…");
  try {
    const res = await fetch("/api/annotations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rater_id: state.raterId,
        item_id: itemId,
        prompt_id: promptId,
        annotator_name: state.annotatorName,
        fluency: ratingObj.fluency ?? null,
        correctness: ratingObj.correctness ?? null,
        tags: ratingObj.tags || [],
        note: ratingObj.note || "",
        duration_ms: ratingObj.duration_ms ?? null,
        card_order: ratingObj.card_order ?? null,
        updated_at: ratingObj.updated_at,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    setSyncStatus("ok", state.dbBackend === "sqlite-local" ? "Saved to SQLite" : "Saved to DB");
  } catch {
    setSyncStatus("offline", "Saved locally (offline)");
  }
}

/* ---------- 1. LANDING VIEW ---------- */
function renderLanding() {
  $("landingView").hidden = false;
  $("deskView").hidden = true;
  $("chapterPill").hidden = true;
  $("btnMenu").hidden = true;
  $("btnTopCode").hidden = true;
  $("menuPopover").hidden = true;
  $("sessionMeta").textContent = "Adaptive blind queue · Any number of raters";
  updateLandingCoverageBadge();

  const saved = loadSavedProfile();
  if (saved && saved.rater_id && saved.annotator_name) {
    const locRatings = loadLocalRatings(saved.rater_id);
    const rSum = getRaterSummary(locRatings);
    $("returningBanner").hidden = false;
    $("newRaterForm").hidden = true;
    const statusText = rSum.inProgressPromptId
      ? `${saved.annotator_name} · ${rSum.completedPassages} complete + 1 passage in progress`
      : `${saved.annotator_name} · ${rSum.completedPassages} ${rSum.completedPassages === 1 ? "passage" : "passages"} done (${rSum.completedCards} replies)`;
    $("returningSummary").textContent = statusText;
    $("returningCode").textContent = saved.rater_id;
    $("btnQuickResume").textContent = rSum.inProgressPromptId ? "Resume Passage in Progress →" : "Start Next Passage (~3 min) →";
  } else {
    $("returningBanner").hidden = true;
    $("newRaterForm").hidden = false;
    setEntryMode(state.entryMode);
  }
}

function setEntryMode(mode) {
  state.entryMode = mode;
  const isNew = mode === "new";
  $("tabNewRater").classList.toggle("active", isNew);
  $("tabNewRater").setAttribute("aria-selected", String(isNew));
  $("tabResumeCode").classList.toggle("active", !isNew);
  $("tabResumeCode").setAttribute("aria-selected", String(!isNew));
  $("panelNewRater").hidden = !isNew;
  $("panelResumeCode").hidden = isNew;
  $("btnStartSession").textContent = isNew ? "Start My First Passage (~3 min) →" : "Restore My Progress →";
  updateStartBtn();
}

function updateStartBtn() {
  if (state.entryMode === "new") {
    $("btnStartSession").disabled = !$("annotatorName").value.trim();
  } else {
    $("btnStartSession").disabled = normalizeCode($("resumeCodeInput").value).length < 4;
  }
}

async function openRaterSession(raterId, annotatorName, specificPromptId = null) {
  state.raterId = normalizeCode(raterId);
  state.annotatorName = annotatorName.trim() || state.raterId.split("-")[0];
  state.showingBreak = false;
  state.drawerOpen = false;

  await fetchDbStats();
  const { ratings, dbName } = await loadRaterRatingsFromDb(state.raterId);
  state.ratings = ratings;
  if (dbName && !annotatorName.trim()) state.annotatorName = dbName;
  saveLocalRatings();

  const chosenPrompt = specificPromptId || pickOptimalPassage();
  $("landingView").hidden = true;
  $("deskView").hidden = false;
  $("chapterPill").hidden = false;
  $("btnMenu").hidden = false;
  $("btnTopCode").hidden = false;
  $("topCodeVal").textContent = state.raterId;

  if (!chosenPrompt) {
    // Rater has completed ALL 40 passages!
    state.activePromptId = state.passageList[0]?.prompt_id || null;
    state.activeItemOrder = getOrderedItemsForPassage(state.raterId, state.activePromptId);
    state.showingBreak = true;
    renderDesk();
    return;
  }

  enterPassage(chosenPrompt);
}

function enterPassage(promptId) {
  state.activePromptId = promptId;
  state.activeItemOrder = getOrderedItemsForPassage(state.raterId, promptId);
  state.showingBreak = false;
  state.drawerOpen = false;

  // Start on first unrated card inside this passage (or 0 if all done)
  let firstUnrated = state.activeItemOrder.findIndex((iid) => !isComplete(state.ratings[iid]));
  state.itemIdx = firstUnrated >= 0 ? firstUnrated : 0;
  state.cardShownAt = performance.now();

  saveActiveProfile();
  claimPassage(promptId);
  renderDesk();
}

/* ---------- 2. DESK RENDERING ---------- */
function renderDesk() {
  const pObj = getPassageObj(state.activePromptId);
  if (!pObj) return;

  const rSum = getRaterSummary();
  const pProg = getPassageProgress(pObj.prompt_id);

  $("sessionMeta").textContent = `${state.annotatorName} · ${rSum.completedPassages} ${rSum.completedPassages === 1 ? "passage" : "passages"} done`;
  $("chapterReadout").textContent = `Passage #${pObj.index} · ${pProg.done}/${pProg.total}`;
  $("menuOverallStat").textContent = `${state.annotatorName} (${state.raterId}): ${rSum.completedPassages} passages · ${rSum.completedCards} replies`;

  // Left reading margin (stable context)
  $("panePassageTitle").textContent = `Passage #${pObj.index}`;
  $("panePassageSub").textContent = `${pProg.done}/${pProg.total} rated`;
  $("questionText").textContent = pObj.question;
  $("referenceText").textContent = pObj.reference_answer;
  $("referenceText").hidden = !state.refVisible;
  $("btnToggleRef").textContent = state.refVisible ? "Hide" : "Show";

  $("passageText").textContent = pObj.passage;
  $("passageText").hidden = !state.passageVisible;
  $("btnTogglePassage").textContent = state.passageVisible ? "Collapse" : "Expand";

  // Signature 18-cell clickable proofing strip
  $("passageDoneText").textContent = `${pProg.done} / ${pProg.total} rated`;
  const strip = $("proofingStrip");
  strip.innerHTML = "";
  state.activeItemOrder.forEach((iid, idx) => {
    const rec = state.ratings[iid];
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "proof-cell"
      + (isComplete(rec) ? " rated" : isPartial(rec) ? " partial" : "")
      + (!state.showingBreak && idx === state.itemIdx ? " active" : "");
    btn.title = `Reply ${idx + 1} (${iid})${isComplete(rec) ? " · Rated" : ""}`;
    btn.setAttribute("aria-label", `Jump to reply ${idx + 1} of ${state.activeItemOrder.length}`);
    btn.addEventListener("click", () => {
      state.showingBreak = false;
      state.drawerOpen = false;
      state.itemIdx = idx;
      state.cardShownAt = performance.now();
      renderDesk();
    });
    strip.appendChild(btn);
  });

  // Break / Completion card vs. Active Blind Folio
  if (state.showingBreak) {
    $("breakCard").hidden = false;
    $("activeCardWrap").hidden = true;
    const all40Done = rSum.completedPassages >= state.passageList.length;
    $("breakBadge").textContent = all40Done
      ? `All ${state.passageList.length} Passages Complete!`
      : `Passage #${pObj.index} Complete · ${pProg.done} / ${pProg.total} Saved`;
    $("breakTitle").textContent = all40Done
      ? "Incredible — you've rated every single passage in the study!"
      : "Thank you — every reply for this passage is saved!";
    $("breakDesc").textContent = all40Done
      ? "All 720 blind outputs are safely stored in the database. You can download a personal copy or return home anytime."
      : "This single passage already balances all 18 blind model variants cleanly. Rest your eyes, evaluate another 3-minute passage if you'd like, or stop right here.";
    $("breakStats").textContent = `Your contribution: ${rSum.completedPassages} ${rSum.completedPassages === 1 ? "passage" : "passages"} · ${rSum.completedCards} replies saved`;
    $("breakCodeVal").textContent = state.raterId;
    $("btnBreakNext").hidden = all40Done;
    $("btnBreakPause").textContent = all40Done ? "Export My Ratings" : "I'm Done for Now";
    return;
  }

  $("breakCard").hidden = true;
  $("activeCardWrap").hidden = false;

  const itemId = state.activeItemOrder[state.itemIdx];
  const item = state.dataset.items[itemId];
  const rating = state.ratings[itemId] || {};

  $("itemInPassage").textContent = `Reply ${state.itemIdx + 1} of ${state.activeItemOrder.length}`;
  $("itemIdBadge").textContent = itemId;
  const pill = $("scriptPill");
  pill.textContent = item.display_script;
  pill.className = "script-pill" + (item.display_script === "Romanized" ? " romanized" : "");

  // Hero unclipped blind response folio
  const respEl = $("responseText");
  const respText = (item.response || "").trim();
  const wc = countWords(respText);
  $("wordCountBadge").textContent = wc === 1 ? "1 word" : `${wc} words`;
  if (respText) {
    respEl.textContent = item.response;
    respEl.classList.remove("empty-resp");
  } else {
    respEl.textContent = "[Empty output generated by model]";
    respEl.classList.add("empty-resp");
  }

  // Saved indicator
  const ind = $("savedIndicator");
  ind.classList.remove("is-saved", "is-partial");
  if (isComplete(rating)) {
    ind.textContent = "✓ Rated";
    ind.classList.add("is-saved");
  } else if (isPartial(rating)) {
    ind.textContent = "1 click left";
    ind.classList.add("is-partial");
  } else {
    ind.textContent = "Not rated";
  }

  // Radio states (with full ARIA)
  document.querySelectorAll("#fluencyGroup .scale-btn").forEach((b) => {
    const active = Number(b.dataset.val) === rating.fluency;
    b.classList.toggle("active", active);
    b.setAttribute("aria-checked", String(active));
  });
  document.querySelectorAll("#correctnessGroup .corr-btn").forEach((b) => {
    const active = Number(b.dataset.val) === rating.correctness;
    b.classList.toggle("active", active);
    b.setAttribute("aria-checked", String(active));
  });

  // Issue tags drawer
  const tags = rating.tags || [];
  const hasExtra = tags.length > 0 || Boolean(rating.note && rating.note.trim());
  const openDrawer = state.drawerOpen || hasExtra;
  $("drawerBody").hidden = !openDrawer;
  $("btnToggleTags").setAttribute("aria-expanded", String(openDrawer));
  $("drawerToggleLabel").textContent = openDrawer ? "− Hide issue tags & note" : "+ Flag an issue or add a note (optional)";
  const dCount = $("drawerCount");
  if (tags.length > 0) {
    dCount.textContent = `${tags.length} flagged`;
    dCount.hidden = false;
  } else {
    dCount.hidden = true;
  }

  const activeTags = new Set(tags);
  document.querySelectorAll("#tagGroup .tag-chip").forEach((b) => {
    const active = activeTags.has(b.dataset.tag);
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
  });
  $("noteInput").value = rating.note || "";

  $("btnPrevItem").disabled = state.itemIdx === 0;
  const isLast = state.itemIdx === state.activeItemOrder.length - 1;
  $("btnNextItem").textContent = isLast ? "Complete Passage →" : "Next →";
}

function updateRating(patch, triggerAutoNext = false) {
  const itemId = state.activeItemOrder[state.itemIdx];
  const promptId = state.activePromptId;
  const prev = state.ratings[itemId] || { prompt_id: promptId, tags: [], note: "", duration_ms: 0 };
  const wasComplete = isComplete(prev);

  // Silent dwell-time tracking (capped at 5 min per card to ignore breaks)
  const nowPerf = performance.now();
  const elapsed = state.cardShownAt ? Math.min(300000, Math.max(0, Math.round(nowPerf - state.cardShownAt))) : 0;
  const totalDur = prev.duration_ms ? Math.min(600000, prev.duration_ms + elapsed) : elapsed;
  state.cardShownAt = nowPerf;

  const nextObj = {
    ...prev,
    ...patch,
    prompt_id: promptId,
    duration_ms: totalDur,
    card_order: state.itemIdx,
    updated_at: new Date().toISOString(),
  };
  state.ratings[itemId] = nextObj;

  pushRatingToDb(itemId, promptId, nextObj);
  renderDesk();

  // Gentle auto-advance only if enabled, card JUST became complete, AND tag drawer isn't open
  if (triggerAutoNext && state.prefs.autoNext && !wasComplete && isComplete(nextObj) && !state.drawerOpen) {
    clearTimeout(updateRating._t);
    updateRating._t = setTimeout(() => {
      if (state.activeItemOrder[state.itemIdx] === itemId && !state.showingBreak) stepItem(1);
    }, 380);
  }
}

function stepItem(delta) {
  state.drawerOpen = false;
  if (delta > 0 && state.itemIdx >= state.activeItemOrder.length - 1) {
    // Check if any unrated card remains in THIS passage before celebrating
    const missingIdx = state.activeItemOrder.findIndex((iid) => !isComplete(state.ratings[iid]));
    if (missingIdx >= 0) {
      state.itemIdx = missingIdx;
      state.cardShownAt = performance.now();
      showToast(`Jumped to unrated reply #${missingIdx + 1} before finishing passage.`);
      renderDesk();
      return;
    }
    state.showingBreak = true;
    fetchDbStats(); // refresh global stats in background for next-passage pick
    renderDesk();
    return;
  }
  state.showingBreak = false;
  state.itemIdx = Math.max(0, Math.min(state.activeItemOrder.length - 1, state.itemIdx + delta));
  state.cardShownAt = performance.now();
  renderDesk();
}

function jumpNextUnrated() {
  state.showingBreak = false;
  state.drawerOpen = false;
  const n = state.activeItemOrder.length;
  for (let off = 1; off <= n; off++) {
    const idx = (state.itemIdx + off) % n;
    if (!isComplete(state.ratings[state.activeItemOrder[idx]])) {
      state.itemIdx = idx;
      state.cardShownAt = performance.now();
      renderDesk();
      return;
    }
  }
  showToast("All 18 replies in this passage are rated!");
}

/* ---------- PASSAGE PICKER MODAL (OPTIONAL OVERRIDE) ---------- */
async function openPassagePicker() {
  $("menuPopover").hidden = true;
  $("pickerModal").hidden = false;
  await fetchDbStats();

  const recId = pickOptimalPassage(null);
  const recObj = recId ? getPassageObj(recId) : null;
  $("pickerHint").textContent = recObj ? `Recommended next: Passage #${recObj.index}` : "You have completed all 40 passages!";

  const grid = $("pickerGrid");
  grid.innerHTML = "";
  const pStats = state.dbStats.passages || {};

  for (const p of state.passageList) {
    const myProg = getPassageProgress(p.prompt_id);
    const st = pStats[p.prompt_id];
    const teamCount = st ? (st.completed_raters || []).length : 0;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "picker-tile"
      + (p.prompt_id === state.activePromptId ? " current" : "")
      + (myProg.complete ? " done" : "");
    btn.innerHTML = `
      <div class="picker-tile-top">
        <span>Passage #${p.index}</span>
        <span>${myProg.complete ? "✓" : `${myProg.done}/18`}</span>
      </div>
      <div class="picker-tile-sub">Team: ${teamCount} ${teamCount === 1 ? "rater" : "raters"}</div>
      <div class="picker-tile-q">${escapeHtml(p.question)}</div>
    `;
    btn.addEventListener("click", () => {
      $("pickerModal").hidden = true;
      enterPassage(p.prompt_id);
    });
    grid.appendChild(btn);
  }
}

/* ---------- COORDINATOR COVERAGE DASHBOARD (ANY-N HEATMAP) ---------- */
async function openAdminModal() {
  $("menuPopover").hidden = true;
  $("adminModal").hidden = false;
  $("adminBackendInfo").textContent = "Loading live coverage from database…";
  $("adminKpis").innerHTML = "";
  $("adminAnchorMap").innerHTML = "";
  $("adminCoreMap").innerHTML = "";
  $("adminRaterList").innerHTML = "";

  await fetchDbStats();
  const g = getGlobalCoverageSummary();
  const raters = state.dbStats.raters || [];
  const pStats = state.dbStats.passages || {};

  $("adminBackendInfo").textContent = `Backend: ${state.dbBackend} · ${state.dbStats.totals.total_ratings} total completed ratings across ${raters.length} unique ${raters.length === 1 ? "rater" : "raters"}`;

  // 4 Hero KPI cards
  const kpis = [
    { label: "Unique Raters", val: String(raters.length), sub: `${state.dbStats.totals.total_ratings} ratings saved` },
    { label: "Passages ≥1 Rater", val: `${g.cov1}/${g.totalPassages}`, sub: `${Math.round((g.cov1 / Math.max(g.totalPassages, 1)) * 100)}% first-pass` },
    { label: "Double-Rated ≥2", val: `${g.cov2}/${g.totalPassages}`, sub: `${Math.round((g.cov2 / Math.max(g.totalPassages, 1)) * 100)}% full overlap` },
    { label: "Anchor IRR ≥2", val: `${g.anchorCov2}/5`, sub: `${g.anchorCov3}/5 at ≥3 raters` },
  ];
  $("adminKpis").innerHTML = kpis.map((k) => `
    <div class="kpi-box">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");

  // 40-Passage Coverage Map (5 Anchors + 35 Core)
  const makeCell = (p) => {
    const st = pStats[p.prompt_id] || {};
    const c = (st.completed_raters || []).length;
    const live = (st.active_claims || []).length > 0;
    const cls = c >= 3 ? "c3" : c === 2 ? "c2" : c === 1 ? "c1" : "";
    const el = document.createElement("div");
    el.className = `hm-cell ${cls}${live ? " live" : ""}`;
    el.title = `Passage #${p.index} (${p.prompt_id}) · ${p.is_anchor ? "ANCHOR · " : ""}${c} complete rater(s)${live ? " · Active now" : ""}`;
    el.textContent = `#${p.index} · ${c}×`;
    return el;
  };
  for (const p of state.passageList.filter((x) => x.is_anchor)) $("adminAnchorMap").appendChild(makeCell(p));
  for (const p of state.passageList.filter((x) => !x.is_anchor)) $("adminCoreMap").appendChild(makeCell(p));

  // Per-rater audit table
  $("adminRaterCount").textContent = String(raters.length);
  const list = $("adminRaterList");
  if (raters.length === 0) {
    list.innerHTML = `<div class="export-hint">No ratings recorded in the database yet.</div>`;
  } else {
    for (const r of raters) {
      const medSec = r.median_duration_ms != null ? `${(r.median_duration_ms / 1000).toFixed(1)}s/reply` : "—";
      const row = document.createElement("div");
      row.className = "admin-row";
      row.innerHTML = `
        <div>
          <div class="admin-row-title">${escapeHtml(r.annotator_name)}</div>
          <div class="admin-row-sub">${escapeHtml(r.rater_id)} · Median pace: ${medSec}</div>
        </div>
        <div class="admin-row-stat">${r.completed_passages} passages<br/>${r.completed_items} replies</div>
      `;
      list.appendChild(row);
    }
  }
}

/* ---------- EXPORT & IMPORT ---------- */
function buildPersonalExport() {
  const records = [];
  for (const [iid, r] of Object.entries(state.ratings)) {
    if (r && (r.fluency != null || r.correctness != null || (r.tags && r.tags.length) || r.note)) {
      records.push({
        rater_id: state.raterId,
        annotator_name: state.annotatorName,
        prompt_id: r.prompt_id || state.dataset.items[iid]?.prompt_id || "",
        item_id: iid,
        fluency: r.fluency ?? null,
        correctness: r.correctness ?? null,
        tags: r.tags || [],
        note: r.note || "",
        duration_ms: r.duration_ms ?? null,
        card_order: r.card_order ?? null,
        updated_at: r.updated_at || null,
      });
    }
  }
  const s = getRaterSummary();
  return {
    study: state.dataset.meta.study,
    schema: "v2_dynamic_pool",
    rater_id: state.raterId,
    annotator_name: state.annotatorName,
    completed_passages: s.completedPassages,
    completed_items: s.completedCards,
    exported_at: new Date().toISOString(),
    annotations: records,
  };
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/* ---------- EVENTS ---------- */
let noteTimer = null;

function closeAllModals() {
  $("guideModal").hidden = true;
  $("exportModal").hidden = true;
  $("adminModal").hidden = true;
  $("pickerModal").hidden = true;
  $("menuPopover").hidden = true;
  $("btnMenu").setAttribute("aria-expanded", "false");
}

function bindEvents() {
  // Entry tabs & form
  $("tabNewRater").addEventListener("click", () => setEntryMode("new"));
  $("tabResumeCode").addEventListener("click", () => setEntryMode("resume"));
  $("annotatorName").addEventListener("input", updateStartBtn);
  $("resumeCodeInput").addEventListener("input", updateStartBtn);

  $("annotatorName").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !$("btnStartSession").disabled) $("btnStartSession").click();
  });
  $("resumeCodeInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !$("btnStartSession").disabled) $("btnStartSession").click();
  });

  $("btnStartSession").addEventListener("click", async () => {
    if (state.entryMode === "new") {
      const name = $("annotatorName").value.trim();
      if (!name) return;
      const code = generateResumeCode(name);
      await openRaterSession(code, name);
      showToast(`Your Resume Code is ${code} — saved automatically.`);
    } else {
      const code = normalizeCode($("resumeCodeInput").value);
      if (code.length < 4) return;
      const { dbName, foundInDb } = await loadRaterRatingsFromDb(code);
      const localFound = Object.keys(loadLocalRatings(code)).length > 0;
      if (!foundInDb && !localFound) {
        showToast(`No prior session found for ${code} — starting fresh under this code.`);
      }
      await openRaterSession(code, dbName || code.split("-")[0]);
    }
  });

  // Returning rater quick-path
  $("btnQuickResume").addEventListener("click", async () => {
    const saved = loadSavedProfile();
    if (saved) await openRaterSession(saved.rater_id, saved.annotator_name);
  });
  $("btnCopyReturningCode").addEventListener("click", () => {
    const saved = loadSavedProfile();
    if (saved) copyToClipboard(saved.rater_id);
  });
  $("btnNewPerson").addEventListener("click", () => {
    $("returningBanner").hidden = true;
    $("newRaterForm").hidden = false;
    $("annotatorName").value = "";
    $("resumeCodeInput").value = "";
    setEntryMode("new");
    $("annotatorName").focus();
  });

  // Reading comfort controls
  $("btnTheme").addEventListener("click", () => {
    state.prefs.theme = state.prefs.theme === "dark" ? "light" : "dark";
    savePrefs();
  });
  $("btnFontUp").addEventListener("click", () => {
    state.prefs.neScale = Math.min(1.28, +(state.prefs.neScale + 0.08).toFixed(2));
    savePrefs();
  });
  $("btnFontDown").addEventListener("click", () => {
    state.prefs.neScale = Math.max(0.86, +(state.prefs.neScale - 0.08).toFixed(2));
    savePrefs();
  });
  $("chkAutoNext").addEventListener("change", (e) => {
    state.prefs.autoNext = e.target.checked;
    savePrefs();
  });

  // Topbar code copy & menu popover
  $("btnTopCode").addEventListener("click", () => copyToClipboard(state.raterId));
  $("btnCopyCodeMenu").addEventListener("click", () => {
    $("menuPopover").hidden = true;
    copyToClipboard(state.raterId);
  });
  $("btnCopyBreakCode").addEventListener("click", () => copyToClipboard(state.raterId));

  $("btnMenu").addEventListener("click", (e) => {
    e.stopPropagation();
    const open = $("menuPopover").hidden;
    $("menuPopover").hidden = !open;
    $("btnMenu").setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (e) => {
    if (!$("menuPopover").hidden && !$("menuPopover").contains(e.target) && e.target !== $("btnMenu")) {
      $("menuPopover").hidden = true;
      $("btnMenu").setAttribute("aria-expanded", "false");
    }
  });

  $("btnJumpNextUnrated").addEventListener("click", () => { $("menuPopover").hidden = true; jumpNextUnrated(); });
  $("btnBrowsePassages").addEventListener("click", openPassagePicker);
  $("btnOpenPickerInline").addEventListener("click", openPassagePicker);
  $("btnClosePicker").addEventListener("click", () => { $("pickerModal").hidden = true; });
  $("pickerModal").addEventListener("click", (e) => { if (e.target === $("pickerModal")) $("pickerModal").hidden = true; });
  $("btnPickerAutoAssign").addEventListener("click", async () => {
    $("pickerModal").hidden = true;
    await fetchDbStats();
    const nextPid = pickOptimalPassage(null);
    if (nextPid) enterPassage(nextPid);
    else showToast("All 40 passages are already complete!");
  });

  $("btnSwitchRater").addEventListener("click", async () => {
    $("menuPopover").hidden = true;
    await fetchDbStats();
    renderLanding();
  });

  // Left context toggles
  $("btnToggleRef").addEventListener("click", () => { state.refVisible = !state.refVisible; renderDesk(); });
  $("btnTogglePassage").addEventListener("click", () => { state.passageVisible = !state.passageVisible; renderDesk(); });
  $("btnToggleTags").addEventListener("click", () => { state.drawerOpen = !state.drawerOpen; renderDesk(); });

  // Break card actions (Adaptive Next Passage!)
  $("btnBreakNext").addEventListener("click", async () => {
    await fetchDbStats();
    const nextPid = pickOptimalPassage(state.activePromptId);
    if (nextPid) {
      enterPassage(nextPid);
    } else {
      showToast("You've finished all 40 passages!");
      renderDesk();
    }
  });
  $("btnBreakPause").addEventListener("click", async () => {
    const rSum = getRaterSummary();
    if (rSum.completedPassages >= state.passageList.length) {
      $("exportSummary").innerHTML = `<strong>${escapeHtml(state.annotatorName)}</strong> (${escapeHtml(state.raterId)}): <strong>${rSum.completedPassages} passages · ${rSum.completedCards} replies</strong> rated.`;
      $("exportModal").hidden = false;
      return;
    }
    showToast(`All saved! Resume Code: ${state.raterId}`);
    await fetchDbStats();
    renderLanding();
  });

  // Rating controls
  document.querySelectorAll("#fluencyGroup .scale-btn").forEach((b) => {
    b.addEventListener("click", () => updateRating({ fluency: Number(b.dataset.val) }, true));
  });
  document.querySelectorAll("#correctnessGroup .corr-btn").forEach((b) => {
    b.addEventListener("click", () => updateRating({ correctness: Number(b.dataset.val) }, true));
  });
  document.querySelectorAll("#tagGroup .tag-chip").forEach((b) => {
    b.addEventListener("click", () => {
      state.drawerOpen = true;
      const iid = state.activeItemOrder[state.itemIdx];
      const set = new Set((state.ratings[iid] && state.ratings[iid].tags) || []);
      const t = b.dataset.tag;
      if (set.has(t)) set.delete(t); else set.add(t);
      updateRating({ tags: Array.from(set) }, false);
    });
  });

  $("noteInput").addEventListener("input", (e) => {
    const iid = state.activeItemOrder[state.itemIdx];
    const pid = state.activePromptId;
    const prev = state.ratings[iid] || { prompt_id: pid, tags: [] };
    const nextObj = { ...prev, prompt_id: pid, note: e.target.value, card_order: state.itemIdx, updated_at: new Date().toISOString() };
    state.ratings[iid] = nextObj;
    saveLocalRatings();
    clearTimeout(noteTimer);
    noteTimer = setTimeout(() => pushRatingToDb(iid, pid, nextObj), 450);
  });

  $("btnPrevItem").addEventListener("click", () => stepItem(-1));
  $("btnNextItem").addEventListener("click", () => stepItem(1));

  // Guide modal
  $("btnGuide").addEventListener("click", () => { $("guideModal").hidden = false; });
  $("btnLandingGuide").addEventListener("click", () => { $("guideModal").hidden = false; });
  $("btnCloseGuide").addEventListener("click", () => { $("guideModal").hidden = true; });
  $("guideModal").addEventListener("click", (e) => { if (e.target === $("guideModal")) $("guideModal").hidden = true; });

  // Personal export & import
  $("btnExport").addEventListener("click", () => {
    $("menuPopover").hidden = true;
    const s = getRaterSummary();
    $("exportSummary").innerHTML = `<strong>${escapeHtml(state.annotatorName)}</strong> (<span class="mono">${escapeHtml(state.raterId)}</span>): <strong>${s.completedPassages} passages · ${s.completedCards} replies</strong> rated.`;
    $("exportModal").hidden = false;
  });
  $("btnCloseExport").addEventListener("click", () => { $("exportModal").hidden = true; });
  $("exportModal").addEventListener("click", (e) => { if (e.target === $("exportModal")) $("exportModal").hidden = true; });

  $("btnDownloadJson").addEventListener("click", () => {
    const obj = buildPersonalExport();
    downloadBlob(JSON.stringify(obj, null, 2), `nepali_eval_${state.raterId}.json`, "application/json");
    showToast("Downloaded JSON backup!");
  });

  $("btnDownloadCsv").addEventListener("click", () => {
    const obj = buildPersonalExport();
    const cols = ["rater_id", "annotator_name", "prompt_id", "item_id", "fluency", "correctness", "tags", "note", "duration_ms", "card_order", "updated_at"];
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const rows = [cols.join(",")];
    for (const r of obj.annotations) {
      rows.push([
        esc(r.rater_id), esc(r.annotator_name), esc(r.prompt_id), esc(r.item_id),
        esc(r.fluency), esc(r.correctness), esc((r.tags || []).join(";")), esc(r.note),
        esc(r.duration_ms), esc(r.card_order), esc(r.updated_at),
      ].join(","));
    }
    downloadBlob(rows.join("\n"), `nepali_eval_${state.raterId}.csv`, "text/csv;charset=utf-8");
    showToast("Downloaded CSV backup!");
  });

  $("btnImport").addEventListener("click", () => { $("menuPopover").hidden = true; $("fileImport").click(); });
  $("fileImport").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const obj = JSON.parse(String(reader.result));
        const list = obj.annotations || [];
        for (const r of list) {
          if (!r.item_id) continue;
          const pid = r.prompt_id || state.dataset.items[r.item_id]?.prompt_id || "";
          state.ratings[r.item_id] = {
            prompt_id: pid,
            fluency: r.fluency ?? null,
            correctness: r.correctness ?? null,
            tags: r.tags || [],
            note: r.note || "",
            duration_ms: r.duration_ms ?? null,
            card_order: r.card_order ?? null,
            updated_at: r.updated_at || new Date().toISOString(),
          };
        }
        saveLocalRatings();
        if (state.dbBackend !== "local-only" && list.length) {
          await fetch("/api/annotations", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              batch: list.map((r) => ({
                ...r,
                rater_id: state.raterId,
                annotator_name: state.annotatorName,
                prompt_id: r.prompt_id || state.dataset.items[r.item_id]?.prompt_id || "",
              })),
            }),
          });
        }
        renderDesk();
        showToast(`Imported & synced ${list.length} ratings!`);
      } catch (err) {
        showToast("Could not read JSON file: " + err.message);
      }
    };
    reader.readAsText(f);
    e.target.value = "";
  });

  // Coordinator dashboard
  $("btnAdminView").addEventListener("click", openAdminModal);
  $("btnLandingAdmin").addEventListener("click", openAdminModal);
  $("btnCloseAdmin").addEventListener("click", () => { $("adminModal").hidden = true; });
  $("adminModal").addEventListener("click", (e) => { if (e.target === $("adminModal")) $("adminModal").hidden = true; });
  $("btnRefreshAdmin").addEventListener("click", openAdminModal);

  $("btnDownloadAllJson").addEventListener("click", async () => {
    try {
      const res = await fetch("/api/export?format=json", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const stamp = new Date().toISOString().slice(0, 10);
      downloadBlob(JSON.stringify(data, null, 2), `nepali_slm_ALL_annotations_${stamp}.json`, "application/json");
      showToast(`Downloaded ${data.count} ratings (JSON)!`);
    } catch (err) {
      showToast("Database export failed: " + err.message);
    }
  });

  $("btnDownloadAllCsv").addEventListener("click", async () => {
    try {
      const res = await fetch("/api/export?format=csv", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const csv = await res.text();
      const stamp = new Date().toISOString().slice(0, 10);
      downloadBlob(csv, `nepali_slm_ALL_annotations_${stamp}.csv`, "text/csv;charset=utf-8");
      showToast("Downloaded all ratings (CSV)!");
    } catch (err) {
      showToast("Database CSV export failed: " + err.message);
    }
  });

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    if (e.key === "Escape") { closeAllModals(); return; }
    if (e.key === "?" && !typing) { $("guideModal").hidden = !$("guideModal").hidden; return; }

    const anyModalOpen = !$("guideModal").hidden || !$("exportModal").hidden || !$("adminModal").hidden || !$("pickerModal").hidden;
    if ($("deskView").hidden || state.showingBreak || anyModalOpen || typing) return;

    if (["1", "2", "3", "4", "5"].includes(e.key)) {
      updateRating({ fluency: Number(e.key) }, true);
    } else if (e.key.toLowerCase() === "q") {
      updateRating({ correctness: 0 }, true);
    } else if (e.key.toLowerCase() === "w") {
      updateRating({ correctness: 1 }, true);
    } else if (e.key.toLowerCase() === "e") {
      updateRating({ correctness: 2 }, true);
    } else if (e.key.toLowerCase() === "t") {
      e.preventDefault();
      state.drawerOpen = !state.drawerOpen;
      renderDesk();
    } else if (e.key === "ArrowRight" || e.key === "Enter") {
      e.preventDefault();
      stepItem(1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepItem(-1);
    }
  });
}

async function init() {
  loadPrefs();
  bindEvents();
  try {
    const res = await fetch("data/blind_items.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    indexDataset(data);
    await fetchDbStats();
    renderLanding();
  } catch (err) {
    $("sessionMeta").textContent = "Failed to load study data";
    $("landingDbStatus").textContent = "Error loading blind_items.json: " + err.message;
    $("landingDbStatus").classList.add("offline");
  }
}

init();
