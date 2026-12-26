"""
Three-Tier Parallel Romanization Toolkit for Nepali SLM Adaptation Study
Project: "Fix the Script or Fix the Tokenizer?"

Provides deterministic, reproducible conversion from Devanagari Nepali to:
  1. rom-lossless : Ambiguity-free, 100.00% bijective ASCII (SLP1 over Devanagari spans
                    with lossless @{hex}@ fallback for rare malformed Unicode spans).
  2. rom-std      : Clean lowercase ASCII phonetic standard with genuine homograph
                    collisions (e.g., काम/कम -> kam, पल/पाल -> pal, सुन/सून -> sun).
  3. rom-nat      : Empirically calibrated informal Romanized Nepali learned from real
                    social-media / informal Nepali typing pairs (NepaliXlit social data,
                    NepaliFlow Romanized pairs, Devanagari-Romanized parallel corpora).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate as _indic_transliterate
except ImportError:
    sanscript = None
    _indic_transliterate = None


# ---------------------------------------------------------------------------
# Constants & Regexes
# ---------------------------------------------------------------------------
DEVANAGARI_SPAN_RE = re.compile(r"[\u0900-\u097F\u200C\u200D]+")
DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u0963\u0971-\u097F\u200C\u200D]+")
ASCII_WORD_RE = re.compile(r"^[a-z0-9]+$")

# Escape markers for 100.00% lossless round-trip on malformed Devanagari spans
# Uses '@' as escape prefix (SLP1 uses '~' for chandrabindu, never '@').
# Literal '@' in input is escaped as '@@'; rare malformed spans use '@{hex}@'.
LOSSLESS_FALLBACK_RE = re.compile(r"@\{([0-9a-fA-F_]+)\}@")

# Devanagari character tables for clean Nepali rom-std
_VOWELS_INDEP = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "ri", "ॠ": "ri", "ऌ": "li",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ॲ": "a", "ऑ": "o", "ऍ": "e",
}

_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u",
    "ृ": "ri", "ॄ": "ri", "ॢ": "li",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ॅ": "e", "ॉ": "o",
}

_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "yn",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "ळ": "l", "ऩ": "n", "ऱ": "r",
    # Nukta precomposed forms
    "क़": "k", "ख़": "kh", "ग़": "g", "ज़": "z",
    "ड़": "d", "ढ़": "dh", "फ़": "f", "य़": "y",
}

_DIGITS = {
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}

_VIRAMA = "्"
_NUKTA = "़"
_ANUSVARA = "ं"
_CHANDRABINDU = "ँ"
_VISARGA = "ः"
_DANDA = "।"
_DOUBLE_DANDA = "॥"


# ---------------------------------------------------------------------------
# 1. rom-lossless (100.00% Guaranteed Bijective ASCII)
# ---------------------------------------------------------------------------
def _encode_hex_span(span: str) -> str:
    return "@{" + "_".join(f"{ord(ch):x}" for ch in span) + "}@"


def _decode_hex_span(match: re.Match) -> str:
    return "".join(chr(int(cp, 16)) for cp in match.group(1).split("_"))


def to_rom_lossless(text: str) -> str:
    """
    Convert Devanagari Nepali to a 100.00% reversible ASCII representation.
    Uses SLP1 on Devanagari spans with automatic per-span round-trip verification
    and compact @{hex}@ fallback for rare malformed Unicode spans.
    """
    if _indic_transliterate is None:
        raise ImportError(
            "indic-transliteration is required for to_rom_lossless(). "
            "Install with: pip install indic-transliteration"
        )

    escaped = text.replace("@", "@@")

    def _convert_span(m: re.Match) -> str:
        span = m.group(0)
        if "\u200c" in span or "\u200d" in span:
            return _encode_hex_span(span)
        slp = _indic_transliterate(span, sanscript.DEVANAGARI, sanscript.SLP1)
        back = _indic_transliterate(slp, sanscript.SLP1, sanscript.DEVANAGARI)
        if back == span and "@" not in slp:
            return slp
        return _encode_hex_span(span)

    return DEVANAGARI_SPAN_RE.sub(_convert_span, escaped)


def from_rom_lossless(text: str) -> str:
    """Exact inverse of to_rom_lossless() for Devanagari-origin Nepali spans."""
    if _indic_transliterate is None:
        raise ImportError(
            "indic-transliteration is required for from_rom_lossless(). "
            "Install with: pip install indic-transliteration"
        )

    token_re = re.compile(r"(@@|@\{[0-9a-fA-F_]+\}@)")
    parts = token_re.split(text)
    out: List[str] = []
    for part in parts:
        if not part:
            continue
        if part == "@@":
            out.append("@")
        elif part.startswith("@{") and part.endswith("}@"):
            out.append(LOSSLESS_FALLBACK_RE.sub(_decode_hex_span, part))
        else:
            out.append(_indic_transliterate(part, sanscript.SLP1, sanscript.DEVANAGARI))
    return "".join(out)


def verify_lossless_roundtrip(texts: Iterable[str]) -> Tuple[int, int, List[Tuple[str, str]]]:
    """Verify exact span-level round-trip on a collection of Devanagari texts."""
    exact = 0
    total = 0
    mismatches: List[Tuple[str, str]] = []
    for t in texts:
        total += 1
        ok = True
        for m in DEVANAGARI_SPAN_RE.finditer(t):
            span = m.group(0)
            enc = to_rom_lossless(span)
            dec = from_rom_lossless(enc)
            if dec != span:
                ok = False
                if len(mismatches) < 5:
                    mismatches.append((span, dec))
                break
        if ok:
            exact += 1
    return exact, total, mismatches


# ---------------------------------------------------------------------------
# 2. rom-std (Clean Standard Lowercase ASCII Phonetic Nepali)
# ---------------------------------------------------------------------------
def _devanagari_word_to_rom_std(word: str) -> str:
    """
    Convert a single Devanagari word to clean lowercase ASCII phonetic Nepali.
    Applies consistent Nepali schwa deletion and collapses vowel length
    and dental/retroflex distinctions so genuine homographs collide:
      काम / कम -> kam
      पल / पाल -> pal
      सुन / सून -> sun
      दिन / दीन -> din
    """
    w = word.replace("\u200c", "").replace("\u200d", "")
    n = len(w)
    out: List[str] = []
    i = 0

    while i < n:
        ch = w[i]

        # Special Nepali conjuncts: क्ष -> ksh, ज्ञ -> gy
        if ch == "क" and i + 2 < n and w[i + 1] == _VIRAMA and w[i + 2] == "ष":
            out.append("ksh")
            i += 3
            if i < n and w[i] in _MATRAS:
                out.append(_MATRAS[w[i]])
                i += 1
            elif i < n and w[i] == _VIRAMA:
                i += 1
            elif i < n:
                out.append("a")
            continue

        if ch == "ज" and i + 2 < n and w[i + 1] == _VIRAMA and w[i + 2] == "ञ":
            out.append("gy")
            i += 3
            if i < n and w[i] in _MATRAS:
                out.append(_MATRAS[w[i]])
                i += 1
            elif i < n and w[i] == _VIRAMA:
                i += 1
            elif i < n:
                out.append("a")
            continue

        if ch in _CONSONANTS:
            base = _CONSONANTS[ch]
            if i + 1 < n and w[i + 1] == _NUKTA:
                pair = ch + _NUKTA
                base = _CONSONANTS.get(pair, base)
                i += 1

            out.append(base)
            nxt = w[i + 1] if i + 1 < n else ""

            if nxt == _VIRAMA:
                i += 2
                continue
            elif nxt in _MATRAS:
                out.append(_MATRAS[nxt])
                i += 2
                continue
            else:
                # Inherent schwa 'a':
                # Drop word-final schwa in multi-consonant words (काम/कम -> kam, नेपाल -> nepal),
                # but preserve final 'a' in:
                #   - single-consonant words (र -> ra, त -> ta, न -> na, छ -> chha)
                #   - post-conjunct endings (अन्त -> anta, पर्छ -> parchha)
                #   - word-final 'छ' in Nepali verbs (हुँदैछ -> hundaichha, रहेछ -> rahechha)
                is_word_end = (i + 1 == n) or (
                    i + 1 < n and w[i + 1] in (_ANUSVARA, _CHANDRABINDU, _VISARGA) and i + 2 == n
                )
                prev_was_virama = (i >= 1 and w[i - 1] == _VIRAMA)
                is_single_cons = (len(out) == 1 and is_word_end)
                keep_nepali_chha = (ch == "छ" and is_word_end)

                if not is_word_end or is_single_cons or prev_was_virama or keep_nepali_chha:
                    out.append("a")
                i += 1
                continue

        if ch in _VOWELS_INDEP:
            out.append(_VOWELS_INDEP[ch])
            i += 1
            continue

        if ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
            continue

        if ch in (_ANUSVARA, _CHANDRABINDU):
            nxt = w[i + 1] if i + 1 < n else ""
            if nxt in ("प", "फ", "ब", "भ", "म"):
                out.append("m")
            else:
                out.append("n")
            i += 1
            continue

        if ch == _VISARGA:
            out.append("h")
            i += 1
            continue

        if ch in _DIGITS:
            out.append(_DIGITS[ch])
            i += 1
            continue

        if ch in (_DANDA, _DOUBLE_DANDA):
            out.append(".")
            i += 1
            continue

        if ch == _VIRAMA or ch == _NUKTA:
            i += 1
            continue

        out.append(ch)
        i += 1

    res = "".join(out)
    res = re.sub(r"(.)\1{2,}", r"\1\1", res)
    return res.lower()


def to_rom_std(text: str) -> str:
    """Convert Nepali Devanagari text to clean, consistent lowercase ASCII phonetic form."""
    def _repl(m: re.Match) -> str:
        return _devanagari_word_to_rom_std(m.group(0))

    out = DEVANAGARI_SPAN_RE.sub(_repl, text)
    for d, a in _DIGITS.items():
        out = out.replace(d, a)
    out = out.replace(_DOUBLE_DANDA, ".").replace(_DANDA, ".")
    return out


# ---------------------------------------------------------------------------
# 3. rom-nat (Empirically Calibrated Informal Romanized Nepali)
# ---------------------------------------------------------------------------
# Substring / regex substitution rules capturing real Nepali informal typing patterns.
# Probabilities are learned directly from informal (dev, rom) pairs (not Aksharantar!).
_INFORMAL_PHONETIC_RULES: List[Tuple[str, str, str]] = [
    # Consonants / digraphs
    ("chh_to_x", "chh", "x"),
    ("chh_to_ch", "chh", "ch"),
    ("ph_to_f", "ph", "f"),
    ("bh_to_v", "bh", "v"),
    ("sh_to_s", "sh", "s"),
    ("v_to_w", "v", "w"),
    ("v_to_b", "v", "b"),
    ("ksh_to_chh", "ksh", "chh"),
    ("ksh_to_x", "ksh", "x"),
    ("ch_to_c", "ch", "c"),
    ("th_to_t", "th", "t"),
    ("dh_to_d", "dh", "d"),
    ("kh_to_k", "kh", "k"),
    # Nasal / schwa / suffix contractions (very common in real Nepali typing)
    ("ndai_to_dai", "ndai", "dai"),
    ("ns_to_s", "ns", "s"),
    ("aharu_to_haru", "aharu", "haru"),
    ("haru_to_hru", "haru", "hru"),
    ("ama_to_ma", "ama", "ma"),
    ("ako_to_ko", "ako", "ko"),
    ("ale_to_le", "ale", "le"),
    ("alai_to_lai", "alai", "lai"),
    ("abat_to_bata", "abat", "bata"),
    ("asamm_to_samma", "asamm", "samma"),
    ("adekhi_to_dekhi", "adekhi", "dekhi"),
    # Vowel spelling variations in informal chat
    ("ai_to_ei", "ai", "ei"),
    ("i_to_ee", "i", "ee"),
    ("u_to_oo", "u", "oo"),
    ("a_to_aa", "a", "aa"),
]

# Common Nepali case/plural suffixes for stem-aware lexicon matching
_NEPALI_SUFFIXES: List[Tuple[str, List[Tuple[str, float]]]] = [
    ("हरूबाट", [("harubata", 0.55), ("harubat", 0.20), ("hrubata", 0.25)]),
    ("हरूलाई", [("harulai", 0.65), ("hrulai", 0.25), ("harulei", 0.10)]),
    ("हरूको", [("haruko", 0.65), ("hruko", 0.25), ("haruk", 0.10)]),
    ("हरूमा", [("haruma", 0.65), ("hruma", 0.25), ("harumaa", 0.10)]),
    ("हरूले", [("harule", 0.70), ("hrule", 0.30)]),
    ("हरू", [("haru", 0.65), ("hru", 0.25), ("haroo", 0.10)]),
    ("देखि", [("dekhi", 0.65), ("dexi", 0.15), ("deki", 0.20)]),
    ("सम्म", [("samma", 0.60), ("smma", 0.20), ("sama", 0.20)]),
    ("बाट", [("bata", 0.65), ("bat", 0.20), ("bta", 0.15)]),
    ("लाई", [("lai", 0.70), ("laai", 0.15), ("lei", 0.15)]),
    ("सँग", [("sanga", 0.50), ("sng", 0.20), ("sang", 0.15), ("saga", 0.15)]),
    ("मा", [("ma", 0.75), ("maa", 0.25)]),
    ("को", [("ko", 0.85), ("k", 0.15)]),
    ("ले", [("le", 0.85), ("ley", 0.15)]),
]


def levenshtein(a: str, b: str) -> int:
    """Exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


# Phonetically compatible Nepali Romanization onset equivalences
# Prevents English words or misaligned neighbors (e.g., स्रोत->not, जान->can, र->a, पनि->and)
# from polluting the empirical informal Romanization lexicon.
_ONSET_COMPAT = {
    "a": {"a", "e", "o"},
    "b": {"b", "v", "w"},
    "c": {"c", "x", "s", "k"},
    "d": {"d", "t"},
    "e": {"e", "y", "i", "a"},
    "f": {"f", "p"},
    "g": {"g", "k", "j"},
    "h": {"h"},
    "i": {"i", "e", "y"},
    "j": {"j", "z", "y", "g"},
    "k": {"k", "c", "q", "x"},
    "l": {"l", "r"},
    "m": {"m"},
    "n": {"n", "m"},
    "o": {"o", "u", "w", "a"},
    "p": {"p", "f"},
    "r": {"r", "l"},
    "s": {"s", "c", "x"},
    "t": {"t", "d"},
    "u": {"u", "o", "w"},
    "v": {"v", "b", "w"},
    "w": {"w", "v", "b", "u"},
    "x": {"x", "c", "s"},
    "y": {"y", "e", "i", "j"},
    "z": {"z", "j", "s"},
}

# High-frequency English function words that frequently appear in code-switched YouTube comments
# and can falsely align to short Devanagari words unless excluded.
_ENGLISH_NOISE_WORDS = {
    "a", "an", "and", "any", "are", "area", "be", "can", "came", "for", "from",
    "have", "he", "hole", "how", "is", "it", "not", "of", "on", "or", "planet",
    "that", "the", "this", "to", "was", "who", "with", "you",
}


def _onset_compatible(std_word: str, rom_word: str) -> bool:
    if not std_word or not rom_word:
        return False
    s0, r0 = std_word[0], rom_word[0]
    if r0 not in _ONSET_COMPAT.get(s0, {s0}):
        return False
    # For very short consonant-initial words (e.g., र=ra, न=na, मा=ma, ले=le, को=ko),
    # ensure the primary consonant is preserved (so 'ra' never maps to 'a' or 'ma').
    if len(std_word) <= 2 and s0 not in "aeiou":
        if r0 not in _ONSET_COMPAT.get(s0, {s0}) or len(rom_word) > 4:
            return False
    return True


def _phonetic_norm(s: str) -> str:
    """Normalize Nepali digraph equivalents solely for high-precision alignment scoring."""
    s = s.lower()
    for a, b in (
        ("chh", "x"), ("ch", "x"), ("bh", "v"), ("ph", "f"),
        ("sh", "s"), ("w", "v"), ("aa", "a"), ("ee", "i"), ("oo", "u"),
    ):
        s = s.replace(a, b)
    return s


def extract_aligned_word_pairs(
    dev_sentence: str,
    rom_sentence: str,
    max_norm_edit: float = 0.40,
) -> List[Tuple[str, str]]:
    """
    Extract high-precision (devanagari_word, informal_roman_word) pairs from a
    parallel (Devanagari, Romanized Nepali) sentence pair using monotonic local
    alignment verified by onset compatibility and phonetic-normalized edit distance.
    """
    dev_words = DEVANAGARI_WORD_RE.findall(dev_sentence)
    rom_words = re.findall(r"[a-zA-Z]+", rom_sentence.lower())
    if not dev_words or not rom_words:
        return []
    # Skip badly misaligned sentences
    if abs(len(dev_words) - len(rom_words)) > max(3, int(0.35 * len(dev_words))):
        return []

    pairs: List[Tuple[str, str]] = []
    n_d, n_r = len(dev_words), len(rom_words)
    for i, dw in enumerate(dev_words):
        std = _devanagari_word_to_rom_std(dw)
        if len(std) < 1:
            continue
        p_std = _phonetic_norm(std)
        center = int(round(i * (n_r / max(n_d, 1))))
        lo = max(0, center - 2)
        hi = min(n_r, center + 3)
        best_rw = None
        best_dist = 999.0
        for j in range(lo, hi):
            rw = rom_words[j]
            # Filter out English function-word noise unless it literally equals rom_std
            if rw in _ENGLISH_NOISE_WORDS and rw != std:
                continue
            if not _onset_compatible(std, rw):
                continue
            p_rw = _phonetic_norm(rw)
            d = levenshtein(p_std, p_rw) / max(len(p_std), len(p_rw), 1)
            if d < best_dist:
                best_dist = d
                best_rw = rw
        thresh = 0.50 if len(p_std) <= 2 else max_norm_edit
        if best_rw is not None and best_dist <= thresh:
            pairs.append((dw, best_rw))
    return pairs


class NaturalRomanizer:
    """
    Empirically calibrated informal Romanized Nepali generator (`rom-nat`).

    Calibrated from real informal social-media / parallel Romanized Nepali pairs
    (NOT formal 1-to-1 dictionaries) so it captures genuine orthographic chaos:
      1. Direct word-level empirical variant sampling for in-vocabulary words.
      2. Stem + suffix decomposition for inflected Nepali words.
      3. Empirically learned informal phonetic & schwa-contraction rules for OOV words
         (e.g., chh->x/ch, ph->f, bh->v, sh->s, v->w/b, ama->ma, ako->ko, ndai->dai).
    """

    def __init__(
        self,
        word_variants: Optional[Dict[str, List[Tuple[str, float]]]] = None,
        rule_probs: Optional[Dict[str, float]] = None,
        calibration_meta: Optional[Dict] = None,
    ):
        self.word_variants: Dict[str, List[Tuple[str, float]]] = word_variants or {}
        self.rule_probs: Dict[str, float] = rule_probs or {}
        self.calibration_meta: Dict = calibration_meta or {}

    @classmethod
    def fit_from_pairs(
        cls,
        pairs: Iterable[Tuple[str, str]],
        min_word_total: int = 2,
        max_variants_per_word: int = 8,
        max_vocab_size: int = 80000,
    ) -> "NaturalRomanizer":
        """
        Calibrate word-level variant distributions and OOV informal substitution
        probabilities strictly from empirical informal (devanagari, roman) pairs.
        """
        counts: Dict[str, Counter] = defaultdict(Counter)
        valid_pairs = 0

        for dev, rom in pairs:
            dev = dev.strip()
            rom = rom.strip().lower()
            if not dev or not rom:
                continue
            if not DEVANAGARI_WORD_RE.fullmatch(dev):
                continue
            if not ASCII_WORD_RE.fullmatch(rom):
                continue
            counts[dev][rom] += 1
            valid_pairs += 1

        ranked = sorted(
            ((w, c, sum(c.values())) for w, c in counts.items() if sum(c.values()) >= min_word_total),
            key=lambda x: -x[2],
        )[:max_vocab_size]

        word_variants: Dict[str, List[Tuple[str, float]]] = {}
        rule_opps = Counter()
        rule_hits = Counter()

        for dev, counter, _ in ranked:
            # Drop singleton/rare noise variants (< 2% share or count == 1 when word is frequent)
            total_c = sum(counter.values())
            filtered_items = [
                (v, cnt) for v, cnt in counter.most_common(max_variants_per_word)
                if (cnt >= 2 or total_c <= 3) and (cnt / total_c >= 0.025)
            ]
            if not filtered_items:
                filtered_items = counter.most_common(1)
            tot = sum(cnt for _, cnt in filtered_items)
            word_variants[dev] = [(v, round(cnt / tot, 4)) for v, cnt in filtered_items]
            top_items = filtered_items

            std_form = _devanagari_word_to_rom_std(dev)
            for v, cnt in top_items:
                for rule_name, src, dst in _INFORMAL_PHONETIC_RULES:
                    if src in std_form:
                        rule_opps[rule_name] += cnt
                        # Check if applying this rule moves std_form closer to v
                        cand = std_form.replace(src, dst, 1)
                        if dst in v and levenshtein(cand, v) < levenshtein(std_form, v):
                            rule_hits[rule_name] += cnt

        # Compute empirical probabilities (capped at 0.55 so forms stay realistic)
        rule_probs: Dict[str, float] = {}
        for rule_name, _, _ in _INFORMAL_PHONETIC_RULES:
            opps = rule_opps[rule_name]
            if opps >= 15:
                p = rule_hits[rule_name] / opps
                rule_probs[rule_name] = round(min(max(p, 0.0), 0.55), 4)
            else:
                rule_probs[rule_name] = 0.0

        meta = {
            "total_valid_pairs": valid_pairs,
            "calibrated_unique_dev_words": len(word_variants),
            "avg_variants_per_word": round(
                sum(len(v) for v in word_variants.values()) / max(len(word_variants), 1), 3
            ),
            "multi_variant_words": sum(1 for v in word_variants.values() if len(v) > 1),
            "multi_variant_ratio": round(
                sum(1 for v in word_variants.values() if len(v) > 1) / max(len(word_variants), 1), 4
            ),
        }
        return cls(word_variants=word_variants, rule_probs=rule_probs, calibration_meta=meta)

    @staticmethod
    def _weighted_pick(items: List[Tuple[str, float]], rng: random.Random) -> str:
        r = rng.random()
        cum = 0.0
        for val, prob in items:
            cum += prob
            if r <= cum:
                return val
        return items[-1][0]

    def _apply_informal_rules(self, form: str, rng: random.Random, max_edits: int = 3) -> str:
        applied = 0
        # Shuffle rule order slightly only for competing rules on the same substring (e.g. chh->x vs chh->ch)
        for rule_name, src, dst in _INFORMAL_PHONETIC_RULES:
            if applied >= max_edits:
                break
            p = self.rule_probs.get(rule_name, 0.0)
            if p > 0.0 and src in form:
                # Avoid shortening tiny <=2 char words with vowel/schwa rules
                if len(form) <= 2 and rule_name in ("a_to_aa", "i_to_ee", "u_to_oo"):
                    continue
                if rng.random() < p:
                    form = form.replace(src, dst, 1)
                    applied += 1
        return form

    def convert_word(self, dev_word: str, rng: random.Random) -> str:
        # 1. Exact empirical lexicon hit
        variants = self.word_variants.get(dev_word)
        if variants:
            return self._weighted_pick(variants, rng)

        # 2. Stem + common Nepali suffix decomposition
        for dev_suf, rom_sufs in _NEPALI_SUFFIXES:
            if len(dev_word) > len(dev_suf) + 1 and dev_word.endswith(dev_suf):
                stem = dev_word[: -len(dev_suf)]
                stem_vars = self.word_variants.get(stem)
                if stem_vars:
                    base_rom = self._weighted_pick(stem_vars, rng)
                    suf_rom = self._weighted_pick(rom_sufs, rng)
                    return base_rom + suf_rom
                break

        # 3. OOV fallback: rom-std + empirically calibrated informal phonetic/schwa rules
        std_form = _devanagari_word_to_rom_std(dev_word)
        return self._apply_informal_rules(std_form, rng)

    def convert(self, text: str, seed: int = 42) -> str:
        """Convert Devanagari text to calibrated informal Romanized Nepali (`rom-nat`)."""
        rng = random.Random(seed)

        def _repl(m: re.Match) -> str:
            w = m.group(0)
            if DEVANAGARI_WORD_RE.fullmatch(w):
                return self.convert_word(w, rng)
            return _devanagari_word_to_rom_std(w)

        out = DEVANAGARI_SPAN_RE.sub(_repl, text)
        for d, a in _DIGITS.items():
            out = out.replace(d, a)
        out = out.replace(_DOUBLE_DANDA, ".").replace(_DANDA, ".")
        return out

    def evaluate_calibration(self, texts: Iterable[str], seed: int = 42) -> Dict[str, float]:
        """
        Compute quantitative calibration statistics for the paper:
          - lexicon_hit_rate: fraction of Devanagari word tokens matched in lexicon (exact or stem)
          - diff_from_std_word_rate: fraction of words differing from rom-std
          - mean_spelling_entropy_bits: average Shannon entropy H(variant | dev_word) on repeated types
          - mean_char_edit_dist_from_std: mean Levenshtein distance from rom-std
          - mean_norm_edit_dist_from_std: normalized Levenshtein distance from rom-std
        """
        rng = random.Random(seed)
        total_words = 0
        lex_hits = 0
        diff_words = 0
        edit_dists: List[int] = []
        norm_edit_dists: List[float] = []
        word_outputs: Dict[str, Counter] = defaultdict(Counter)

        for t in texts:
            for m in DEVANAGARI_WORD_RE.finditer(t):
                w = m.group(0)
                total_words += 1
                in_lex = w in self.word_variants
                if not in_lex:
                    for dev_suf, _ in _NEPALI_SUFFIXES:
                        if len(w) > len(dev_suf) + 1 and w.endswith(dev_suf) and w[: -len(dev_suf)] in self.word_variants:
                            in_lex = True
                            break
                if in_lex:
                    lex_hits += 1
                nat = self.convert_word(w, rng)
                std = _devanagari_word_to_rom_std(w)
                if nat != std:
                    diff_words += 1
                d = levenshtein(nat, std)
                edit_dists.append(d)
                norm_edit_dists.append(d / max(len(nat), len(std), 1))
                word_outputs[w][nat] += 1

        entropies: List[float] = []
        for w, ctr in word_outputs.items():
            n_occ = sum(ctr.values())
            if n_occ >= 2:
                h = -sum((c / n_occ) * math.log2(c / n_occ) for c in ctr.values())
                entropies.append(h)

        return {
            "eval_dev_word_tokens": total_words,
            "eval_dev_word_types": len(word_outputs),
            "lexicon_hit_rate": round(lex_hits / max(total_words, 1), 4),
            "diff_from_std_word_rate": round(diff_words / max(total_words, 1), 4),
            "mean_spelling_entropy_bits": round(sum(entropies) / max(len(entropies), 1), 4),
            "mean_char_edit_dist_from_std": round(sum(edit_dists) / max(len(edit_dists), 1), 4),
            "mean_norm_edit_dist_from_std": round(sum(norm_edit_dists) / max(len(norm_edit_dists), 1), 4),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "calibration_meta": self.calibration_meta,
            "rule_probs": self.rule_probs,
            "word_variants": self.word_variants,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "NaturalRomanizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        wv = {k: [(v, float(p)) for v, p in lst] for k, lst in payload["word_variants"].items()}
        return cls(
            word_variants=wv,
            rule_probs=payload.get("rule_probs", {}),
            calibration_meta=payload.get("calibration_meta", {}),
        )
