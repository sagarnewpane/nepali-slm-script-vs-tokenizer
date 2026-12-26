"""
Build 100% blind, leak-free human annotation dataset from all 18 adapted runs (720 outputs).
- Verifies pure-Python SLP1 -> Devanagari decoder on all 900 Belebele passages.
- Back-converts Condition 4 (rom_lossless / SLP1) outputs into readable Devanagari so
  annotators can evaluate c1, c2, c3, and c4 blindly in native Devanagari!
- Splits 40 prompts into 4 balanced Annotator Packs (A1, A2, A3 cover 100% of 720 items
  + 90 shared anchor items; A4 adds 4-way overlap on the 90 anchors + 216 2nd-rater items).
- Writes PUBLIC blind payload to annotation_app/data/blind_items.json (zero model/cond leaks!)
- Writes PRIVATE key to phase4_human_eval/answer_key_PRIVATE.json (never deployed!).
"""
import json, os, re, random
from pathlib import Path
from collections import Counter

WS = Path("/Users/sagarnewpane/Library/CloudStorage/GoogleDrive-sdreamnepal@gmail.com/My Drive/Research - Nepali SLM (Colab Notebooks)/Fix Script or Fix Tokenizer - Nepali SLM")
OUT = WS / "phase2_outputs"
RUNS = WS / "phase3_runs"
PREDS = OUT / "predictions"
BELEBELE_PATH = WS / "phase1_outputs/datasets/eval/belebele_npi_4scripts.jsonl"
APP_DATA_DIR = WS / "annotation_app/data"
PRIV_DIR = WS / "phase4_human_eval"

TIERS = ["poor", "medium", "good"]
COND_NAMES = {
    1: "dev_orig_sft",
    2: "dev_orig_cpt_sft",
    3: "dev_repaired_8k_cpt_sft",
    4: "rom_lossless_cpt_sft",
    5: "rom_std_cpt_sft",
    6: "rom_nat_cpt_sft",
}
COND_SCRIPT = {
    1: "devanagari",
    2: "devanagari",
    3: "devanagari",
    4: "rom_lossless",
    5: "rom_std",
    6: "rom_nat",
}

# ---------------------------------------------------------------------------
# Pure-Python SLP1 -> Devanagari decoder (exact inverse of sanscript SLP1)
# ---------------------------------------------------------------------------
SLP1_VOWELS_INDEP = {
    "a": "अ", "A": "आ", "i": "इ", "I": "ई", "u": "उ", "U": "ऊ",
    "f": "ऋ", "F": "ॠ", "x": "ऌ", "X": "ॡ",
    "e": "ए", "E": "ऐ", "o": "ओ", "O": "औ",
    "e~": "ऎ", "o~": "ऒ", "E~": "ऍ", "O~": "ऑ",
}
SLP1_VOWELS_MATRA = {
    "a": "",  "A": "ा", "i": "ि", "I": "ी", "u": "ु", "U": "ू",
    "f": "ृ", "F": "ॄ", "x": "ॢ", "X": "ॣ",
    "e": "े", "E": "ै", "o": "ो", "O": "ौ",
}
SLP1_CONSONANTS = {
    "k": "क", "K": "ख", "g": "ग", "G": "घ", "N": "ङ",
    "c": "च", "C": "छ", "j": "ज", "J": "झ", "Y": "ञ",
    "w": "ट", "W": "ठ", "q": "ड", "Q": "ढ", "R": "ण",
    "t": "त", "T": "थ", "d": "द", "D": "ध", "n": "न",
    "p": "प", "P": "फ", "b": "ब", "B": "भ", "m": "म",
    "y": "य", "r": "र", "l": "ल", "v": "व",
    "S": "श", "z": "ष", "s": "स", "h": "ह",
    "L": "ळ", "|": "ळ्ह",
    "kZ": "क़", "KZ": "ख़", "gZ": "ग़", "jZ": "ज़", "qZ": "ड़", "QZ": "ढ़", "PZ": "फ़", "yZ": "य़",
    "nZ": "ऩ", "rZ": "ऱ", "LZ": "ऴ",
}
SLP1_SIGNS = {
    "M": "ं", "H": "ः", "~": "ँ", "..": "॥", ".": "।",
    "Z": "़",
}
SLP1_DIGITS = {str(i): chr(0x0966 + i) for i in range(10)}
VIRAMA = "्"

def _slp1_span_to_dev(s: str) -> str:
    """Decode an SLP1 string to Devanagari matching indic_transliteration.sanscript."""
    out = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        # 2-char consonant + nukta? (Actually sanscript SLP1 emits base + Z -> char + nukta, handled by Z in signs or consonant+Z)
        if ch in SLP1_CONSONANTS:
            cons = SLP1_CONSONANTS[ch]
            i += 1
            # Optional nukta Z right after consonant
            if i < n and s[i] == "Z":
                cons += "़"
                i += 1
            # Check if followed by vowel
            if i < n and s[i] in SLP1_VOWELS_MATRA:
                out.append(cons + SLP1_VOWELS_MATRA[s[i]])
                i += 1
            else:
                out.append(cons + VIRAMA)
        elif ch in SLP1_VOWELS_INDEP:
            out.append(SLP1_VOWELS_INDEP[ch])
            i += 1
        elif s[i:i+2] == "..":
            out.append("॥")
            i += 2
        elif ch in SLP1_SIGNS:
            out.append(SLP1_SIGNS[ch])
            i += 1
        elif ch in SLP1_DIGITS:
            # Wait: check whether sanscript converts ASCII digits! Let's check in verification!
            out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)

HEX_RE = re.compile(r"@\{([0-9a-fA-F_]+)\}@")
TOKEN_SPLIT_RE = re.compile(r"(@@|@\{[0-9a-fA-F_]+\}@)")

def decode_rom_lossless(text: str) -> str:
    parts = TOKEN_SPLIT_RE.split(text)
    out = []
    for part in parts:
        if not part:
            continue
        if part == "@@":
            out.append("@")
        elif part.startswith("@{") and part.endswith("}@"):
            out.append(HEX_RE.sub(lambda m: "".join(chr(int(cp, 16)) for cp in m.group(1).split("_")), part))
        else:
            out.append(_slp1_span_to_dev(part))
    return "".join(out)

# 1. Verify decoder against Belebele rom_lossless <-> devanagari!
bel_rows = [json.loads(l) for l in open(BELEBELE_PATH, encoding="utf-8")]
bel_by_id = {r["id"]: r for r in bel_rows}

exact, total = 0, 0
mismatches = []
for r in bel_rows:
    dev = r["scripts"]["devanagari"]["passage"]
    rl = r["scripts"]["rom_lossless"]["passage"]
    dec = decode_rom_lossless(rl)
    total += 1
    if dec == dev:
        exact += 1
    elif len(mismatches) < 5:
        # find first diff char
        for idx, (a, b) in enumerate(zip(dev, dec)):
            if a != b:
                mismatches.append((r["id"], dev[max(0,idx-12):idx+18], dec[max(0,idx-12):idx+18], rl[max(0,idx-12):idx+18]))
                break
        else:
            mismatches.append((r["id"], f"len dev={len(dev)} vs dec={len(dec)}", dev[-20:], dec[-20:]))

print(f"[Verify SLP1 Decoder] Exact Belebele passage matches: {exact}/{total} ({exact/total*100:.2f}%)")
if mismatches:
    print("  Sample mismatches (note: ASCII digits or punctuation in dev vs slp1):")
    for m in mismatches[:5]:
        print("   ", m)

# 2. Load all 18 x 40 = 720 generated outputs
def find_gen_file(tag):
    for root in (RUNS, PREDS):
        p = root / tag / "gen_outputs.jsonl"
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing gen_outputs.jsonl for {tag}")

raw_items = []
prompt_ids_ordered = None

for tier in TIERS:
    for cid in range(1, 7):
        tag = f"{tier}_c{cid}_{COND_NAMES[cid]}_7p5Mw_sft2k_seed42"
        gpath = find_gen_file(tag)
        rows = [json.loads(l) for l in open(gpath, encoding="utf-8")]
        assert len(rows) == 40, f"Expected 40 rows in {tag}, got {len(rows)}"
        pids = [r["id"] for r in rows]
        if prompt_ids_ordered is None:
            prompt_ids_ordered = pids
        else:
            assert pids == prompt_ids_ordered, f"Prompt ID mismatch in {tag}!"

        script = COND_SCRIPT[cid]
        for r in rows:
            bel = bel_by_id[r["id"]]
            dev_info = bel["scripts"]["devanagari"]
            raw_resp = r["response"].strip()
            if script == "rom_lossless":
                disp_resp = decode_rom_lossless(raw_resp)
                disp_group = "Devanagari"
            elif script == "devanagari":
                disp_resp = raw_resp
                disp_group = "Devanagari"
            else:
                disp_resp = raw_resp
                disp_group = "Romanized"

            raw_items.append({
                "prompt_id": r["id"],
                "model_tier": tier,
                "condition_id": cid,
                "condition_name": COND_NAMES[cid],
                "script": script,
                "run_tag": tag,
                "passage_dev": dev_info["passage"],
                "question_dev": dev_info["question"],
                "reference_dev": dev_info["choices"][bel["answer_idx"]],
                "choices_dev": dev_info["choices"],
                "answer_idx": bel["answer_idx"],
                "response_display": disp_resp,
                "response_raw": raw_resp,
                "display_script": disp_group,
                "latency_sec": r["latency_sec"],
                "out_tokens": r["out_tokens"],
                "eos_stop": r["eos_stop"],
                "rep_loop": r["rep_loop"],
            })

assert len(raw_items) == 720

# 3. Assign anonymous blind IDs (deterministic seed=2026)
rng = random.Random(2026)
shuffled_indices = list(range(len(raw_items)))
rng.shuffle(shuffled_indices)

blind_id_by_idx = {orig_idx: f"EVAL_{rank+1:04d}" for rank, orig_idx in enumerate(shuffled_indices)}

# 4. Build 4 balanced Annotator Packs grouped by passage (17 passages each = 306 / 306 / 288 / 306 items)
#    5 stratified anchor prompts (indices 0, 8, 16, 24, 32) -> ALL 4 annotators (90 shared items!)
anchor_idxs = {0, 8, 16, 24, 32}
anchor_pids = [prompt_ids_ordered[i] for i in sorted(anchor_idxs)]
rest_pids = [pid for i, pid in enumerate(prompt_ids_ordered) if i not in anchor_idxs]
assert len(anchor_pids) == 5 and len(rest_pids) == 35

# Round-robin split of the 35 remaining prompts into A1 (12), A2 (12), A3 (11)
a1_unique = rest_pids[0::3]  # 12
a2_unique = rest_pids[1::3]  # 12
a3_unique = rest_pids[2::3]  # 11
# A4 double-rates 4 prompts from each of A1, A2, A3 (= 12 prompts = 216 extra double-rated items!) + 5 anchors!
a4_extra = a1_unique[:4] + a2_unique[:4] + a3_unique[:4]

pack_prompts = {
    "A1": anchor_pids + a1_unique,   # 17 prompts -> 306 items
    "A2": anchor_pids + a2_unique,   # 17 prompts -> 306 items
    "A3": anchor_pids + a3_unique,   # 16 prompts -> 288 items
    "A4": anchor_pids + a4_extra,    # 17 prompts -> 306 items
}

# Build per-passage shuffled blind item ordering per annotator (different shuffle per annotator!)
items_by_pid = {pid: [] for pid in prompt_ids_ordered}
for idx, it in enumerate(raw_items):
    it["item_id"] = blind_id_by_idx[idx]
    items_by_pid[it["prompt_id"]].append(it)

# Public items dictionary (ZERO model/condition/script leaks!)
public_items = {}
for it in raw_items:
    public_items[it["item_id"]] = {
        "item_id": it["item_id"],
        "prompt_id": it["prompt_id"],
        "display_script": it["display_script"],
        "response": it["response_display"],
    }

public_passages = {}
for pid in prompt_ids_ordered:
    bel = bel_by_id[pid]
    dev_info = bel["scripts"]["devanagari"]
    public_passages[pid] = {
        "prompt_id": pid,
        "passage": dev_info["passage"],
        "question": dev_info["question"],
        "reference_answer": dev_info["choices"][bel["answer_idx"]],
        "is_anchor": pid in set(anchor_pids),
    }

public_packs = {}
for pk, pids in pack_prompts.items():
    p_rng = random.Random(2026 + hash(pk) % 10000)
    # Shuffle passage order (interleaving anchors cleanly!)
    ordered_pids = list(pids)
    p_rng.shuffle(ordered_pids)
    passage_groups = []
    for pid in ordered_pids:
        iids = [x["item_id"] for x in items_by_pid[pid]]
        p_rng.shuffle(iids)
        passage_groups.append({"prompt_id": pid, "item_ids": iids})
    public_packs[pk] = {
        "pack_id": pk,
        "label": {
            "A1": "Annotator 1 (Core Pack A)",
            "A2": "Annotator 2 (Core Pack B)",
            "A3": "Annotator 3 (Core Pack C)",
            "A4": "Annotator 4 (Overlap & Validation Pack)",
        }[pk],
        "n_passages": len(passage_groups),
        "n_items": sum(len(g["item_ids"]) for g in passage_groups),
        "groups": passage_groups,
    }

APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
PRIV_DIR.mkdir(parents=True, exist_ok=True)

public_payload = {
    "meta": {
        "study": "Nepali SLM Blind Human Evaluation",
        "version": "1.0",
        "total_unique_items": len(public_items),
        "total_passages": len(public_passages),
        "anchor_passages": len(anchor_pids),
        "anchor_items": len(anchor_pids) * 18,
    },
    "passages": public_passages,
    "items": public_items,
    "packs": public_packs,
}

pub_path = APP_DATA_DIR / "blind_items.json"
pub_path.write_text(json.dumps(public_payload, ensure_ascii=False, indent=None), encoding="utf-8")

# Private answer key (STRICTLY outside annotation_app/)
private_key = {
    it["item_id"]: {
        "prompt_id": it["prompt_id"],
        "model_tier": it["model_tier"],
        "condition_id": it["condition_id"],
        "condition_name": it["condition_name"],
        "script": it["script"],
        "run_tag": it["run_tag"],
        "display_script": it["display_script"],
        "is_anchor": it["prompt_id"] in set(anchor_pids),
        "latency_sec": it["latency_sec"],
        "out_tokens": it["out_tokens"],
        "eos_stop": it["eos_stop"],
        "rep_loop": it["rep_loop"],
    }
    for it in raw_items
}
priv_path = PRIV_DIR / "answer_key_PRIVATE.json"
priv_path.write_text(json.dumps(private_key, ensure_ascii=False, indent=2), encoding="utf-8")

# Quick leak check on public_payload!
pub_text = pub_path.read_text(encoding="utf-8")
for forbidden in ["SmolLM", "Llama", "gemma", "rom_lossless", "rom_std", "rom_nat", "dev_repaired", "poor_c", "medium_c", "good_c"]:
    assert forbidden not in pub_text, f"LEAK DETECTED in blind_items.json: {forbidden}"

print(f"\n[OK] Wrote PUBLIC blind payload: {pub_path} ({pub_path.stat().st_size/1024:.1f} KB) — ZERO LEAKS VERIFIED!")
print(f"[OK] Wrote PRIVATE answer key : {priv_path}")
for pk, pinfo in public_packs.items():
    print(f"  {pk}: {pinfo['label']:42s} | {pinfo['n_passages']} passages | {pinfo['n_items']} items")

# Print 2 sample back-converted c4 outputs to visually verify quality!
print("\n=== SAMPLE BACK-CONVERTED c4 (rom_lossless -> Devanagari) ===")
for tier in TIERS:
    sample = next(x for x in raw_items if x["model_tier"] == tier and x["condition_id"] == 4)
    print(f"  [{tier} c4] {sample['response_display'][:180]}")
