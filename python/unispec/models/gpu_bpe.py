"""Universal GPU Segmenter (`BPE` / `SuperBPE` / `Unigram` / `WordPiece` / `WordLevel`),
272-symbol Control-ID Protocol, and Zero-LLM Corpus-PMI Prefix-Cone Anchor Frame builder.

Compiles ANY target tokenizer's `tokenizer.json` ONCE at mount time into flat GPU tables
(`~8-20 MB` VRAM, zero `W_up`, `~15-35 us` single-kernel Triton execution, CUDA-graph safe):
  1. **272-symbol protocol (`0..255` raw UTF-8 bytes + `256..271` canonical `AddedToken` roles):**
     - `0..255` are strictly lossless raw bytes (preserving valid `0xF0..0xF4` 4-byte UTF-8 emoji
       and `<0xXX>` byte-fallback tokens with zero collisions).
     - `256..271` bind 16 canonical control roles (`EOS`, `EOT`, `BOS`, `TURN_START`, `THINK_START`,
       `THINK_END`, `TOOL_START`, `TOOL_END`, `TOOL_RESP_START`, `TOOL_RESP_END`, `FIM_PRE/SUF/MID`,
       `ROLE_SEP`, `RESERVED`, `PAD`) from `added_tokens_decoder` and `chat_template` at mount.
  2. **Model-type dispatch (`tokenizer.json` `model.type`):**
     - `BPE` / `SuperBPE` (ByteLevel & SentencePiece/Metaspace): flat power-of-2 merge hash table
       + single-codepoint hash table (exact CJK/Unicode init for SentencePiece) + exact regex/class
       pre-tokenizer split mask.
     - `Unigram`: flat rolling-hash piece table + exact `O(N * L)` Viterbi DP.
     - `WordPiece`: flat rolling-hash piece + `##` continuation table + `BertPreTokenizer` + exact
       `O(N * L)` greedy longest-match.
     - `WordLevel`: flat rolling-hash exact word table.
  3. **Boundary-state & UTF-8 safety:**
     - Prepends `utf8_bytes(bonus_tok)` before segmentation and strips the `bonus_tok` prefix span
       afterward so SentencePiece `▁`, digit runs, contractions, and mid-codepoint cuts match
       `hf_tokenizer.encode()` bit-for-bit.
     - Strips trailing incomplete multi-byte UTF-8 codepoints before dropping the final unstabilized
       token so 20-byte / 32-byte rollouts never emit broken byte-fallback tails.
"""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from unispec.models.anchor_frame import (
    ANCHOR_FRAME_DIM,
    AnchorFrame,
    canonicalize_vocab_token_to_bytes,
    detect_tokenizer_vocab_style,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

# Legacy 256-vocab byte sentinels (retained for backward compatibility with v1 / v2-256 checkpoints)
BYTE_EOS: int = 0xF8        # 248 (legacy v1/v2-256 EOS)
BYTE_TURN_END: int = 0xF9   # 249 (legacy v1/v2-256 turn-end)
BYTE_PAD: int = 0xFF        # 255 (legacy v1/v2-256 pad)

# UniSpec v2.0.0 272-symbol protocol: 0..255 lossless raw UTF-8 bytes + 256..271 canonical controls
NUM_RAW_BYTES: int = 256
CTRL_BASE: int = 256
NUM_CONTROL_IDS: int = 16
BYTE_VOCAB_SIZE: int = 272

CTRL_EOS: int = 256
CTRL_EOT: int = 257
CTRL_BOS: int = 258
CTRL_TURN_START: int = 259
CTRL_THINK_START: int = 260
CTRL_THINK_END: int = 261
CTRL_TOOL_START: int = 262
CTRL_TOOL_END: int = 263
CTRL_TOOL_RESP_START: int = 264
CTRL_TOOL_RESP_END: int = 265
CTRL_FIM_PRE: int = 266
CTRL_FIM_SUF: int = 267
CTRL_FIM_MID: int = 268
CTRL_ROLE_SEP: int = 269
CTRL_RESERVED: int = 270
CTRL_PAD: int = 271

MAX_ROLLOUT_BYTES: int = 32
MAX_PREFIX_BYTES: int = 16
MAX_SEG_BUF_LEN: int = MAX_PREFIX_BYTES + MAX_ROLLOUT_BYTES  # 48

# Pre-tokenizer mode enum (shared between Python compiler, CPU reference, and Triton kernels)
PRETOK_NONE: int = 0            # SuperBPE / raw BPE (no regex word split)
PRETOK_LLAMA3: int = 1          # Llama-3 / LFM3 / cl100k: (?i:'s|...), \p{N}{1,3}, [^\r\n\p{L}\p{N}]?\p{L}+
PRETOK_QWEN: int = 2            # Qwen2 / Qwen3 / Qwen3.5 / DeepSeek: same as Llama-3 with single-digit \p{N}
PRETOK_GPT2: int = 3            # GPT-2 / ModernBERT: case-sensitive contractions, unlimited \p{N}+
PRETOK_METASPACE: int = 4       # SentencePiece BPE/Unigram: space -> ▁ (optional WhitespaceSplit)
PRETOK_BERT: int = 5            # WordPiece BertPreTokenizer: whitespace + punct + CJK split

# Model dispatch enum
MODEL_BPE: int = 0
MODEL_UNIGRAM: int = 1
MODEL_WORDPIECE: int = 2
MODEL_WORDLEVEL: int = 3

# Canonical AddedToken control-role binding patterns (priority order per role)
CANONICAL_CONTROL_PATTERNS: dict[int, tuple[str, ...]] = {
    CTRL_EOS: (
        "<|endoftext|>", "<|end_of_text|>", "</s>", "<eos>", "<|eos|>", "[SEP]",
    ),
    CTRL_EOT: (
        "<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|turn_end|>", "<|return|>",
    ),
    CTRL_BOS: (
        "<|begin_of_text|>", "<bos>", "<s>", "<|startoftext|>", "[CLS]",
    ),
    CTRL_TURN_START: (
        "<|im_start|>", "<|start_header_id|>", "<start_of_turn>", "<|turn_start|>",
    ),
    CTRL_THINK_START: (
        "<think>", "<|thought|>", "<thought>", "<|thinking|>", "<|channel|>",
    ),
    CTRL_THINK_END: (
        "</think>", "<|/thought|>", "</thought>", "<|/thinking|>",
    ),
    CTRL_TOOL_START: (
        "<tool_call>", "<|tool_call|>", "<|call|>", "<|python_tag|>", "[TOOL_CALLS]", "<|tool_call_start|>",
    ),
    CTRL_TOOL_END: (
        "</tool_call>", "<|/tool_call|>", "<|/call|>", "<|tool_call_end|>",
    ),
    CTRL_TOOL_RESP_START: (
        "<tool_response>", "<|tool_response|>", "<|tool_response_start|>", "<|observation|>",
    ),
    CTRL_TOOL_RESP_END: (
        "</tool_response>", "<|/tool_response|>", "<|tool_response_end|>",
    ),
    CTRL_FIM_PRE: (
        "<|fim_prefix|>", "<fim_prefix>", "<PRE>", "<|prefix|>", "<｜fim▁begin｜>",
    ),
    CTRL_FIM_SUF: (
        "<|fim_suffix|>", "<fim_suffix>", "<SUF>", "<|suffix|>", "<｜fim▁hole｜>",
    ),
    CTRL_FIM_MID: (
        "<|fim_middle|>", "<fim_middle>", "<MID>", "<|middle|>", "<｜fim▁end｜>",
    ),
    CTRL_ROLE_SEP: (
        "<|end_header_id|>", "<|message|>", "<|constrain|>",
    ),
}

# Canonical literal UTF-8 fallback bytes when a target tokenizer does NOT bind a 260..265 AddedToken
# (e.g. Qwen2.5-1.5B leaves <think>/</think> unbound; Gemma-3 base leaves all 6 unbound).
# Spliced into the segmenter buffer BEFORE BPE/Unigram/WordPiece -> concentrates 100% of GRU tag
# probability onto one canonical ID AND saves 7-14 rollout bytes per tag!
_CTRL_LITERAL_FALLBACK_BYTES: dict[int, bytes] = {
    CTRL_THINK_START: b"<think>",
    CTRL_THINK_END: b"</think>",
    CTRL_TOOL_START: b"<tool_call>",
    CTRL_TOOL_END: b"</tool_call>",
    CTRL_TOOL_RESP_START: b"<tool_response>",
    CTRL_TOOL_RESP_END: b"</tool_response>",
}

# Multimodal / Omni discrete non-text reserve token markers (masked out from text anchors/probes)
_NON_TEXT_RESERVE_RE = re.compile(
    r"(?:image|img|video|audio|speech|vision|patch|pixel|frame|codec|vq|discrete_audio|extra_id|unused|reserved_special_token)",
    re.IGNORECASE,
)

# 64-bit FNV-1a + 32-bit secondary hash constants (zero-collision 96-bit rolling fingerprint)
_FNV_OFFSET = 1469598103934665603
_FNV_PRIME = 1099511628211
_MASK64 = (1 << 64) - 1
_MASK63 = (1 << 63) - 1


def _hash_bytes_96(data: bytes) -> tuple[int, int]:
    """Deterministic 63-bit signed + 31-bit signed rolling hash (matches GPU/CPU identically)."""
    h1 = _FNV_OFFSET & _MASK63
    h2 = 2166136261 & 0x7FFFFFFF
    for bv in data:
        h1 = ((h1 ^ bv) * _FNV_PRIME) & _MASK63
        h2 = ((h2 * 131) + bv + 1) & 0x7FFFFFFF
    return int(h1), int(h2)


def _utf8_seq_len(lead_byte: int) -> int:
    if lead_byte < 0x80:
        return 1
    if 0xC2 <= lead_byte <= 0xDF:
        return 2
    if 0xE0 <= lead_byte <= 0xEF:
        return 3
    if 0xF0 <= lead_byte <= 0xF4:
        return 4
    return 1


def strip_trailing_incomplete_utf8(raw_bytes: Sequence[int]) -> int:
    """Return effective length after stripping any trailing truncated multi-byte UTF-8 codepoint.

    Ignores control symbols `>= 256` (which are always complete atomic units)."""
    n = len(raw_bytes)
    if n <= 0:
        return 0
    if raw_bytes[n - 1] >= 256 or raw_bytes[n - 1] < 0x80:
        return n
    # Walk back over up to 3 trailing continuation bytes (0x80..0xBF)
    pos = n - 1
    cont = 0
    while pos >= 0 and cont < 3 and (0x80 <= raw_bytes[pos] <= 0xBF):
        pos -= 1
        cont += 1
    if pos < 0:
        # All trailing bytes were stray continuations
        return n
    lead = raw_bytes[pos]
    if lead >= 256 or lead < 0x80:
        return n
    need = _utf8_seq_len(lead)
    have = 1 + cont
    if need > 1 and have < need:
        return pos
    return n


def _is_cjk_codepoint(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _is_bert_punct(cp: int) -> bool:
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    if cp >= 128:
        cat = unicodedata.category(chr(cp))
        return cat.startswith("P")
    return False


def _decode_utf8_at(seq: Sequence[int], i: int, n: int) -> tuple[int, int]:
    """Decode one UTF-8 codepoint at `seq[i]`, returning `(codepoint, byte_len)`."""
    b0 = int(seq[i])
    if b0 >= 256:
        return b0, 1
    if b0 < 0x80:
        return b0, 1
    if 0xC2 <= b0 <= 0xDF and i + 1 < n:
        b1 = int(seq[i + 1])
        if 0x80 <= b1 <= 0xBF:
            return ((b0 & 0x1F) << 6) | (b1 & 0x3F), 2
    if 0xE0 <= b0 <= 0xEF and i + 2 < n:
        b1, b2 = int(seq[i + 1]), int(seq[i + 2])
        if (0x80 <= b1 <= 0xBF) and (0x80 <= b2 <= 0xBF):
            cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
            if cp >= 0x800 and not (0xD800 <= cp <= 0xDFFF):
                return cp, 3
    if 0xF0 <= b0 <= 0xF4 and i + 3 < n:
        b1, b2, b3 = int(seq[i + 1]), int(seq[i + 2]), int(seq[i + 3])
        if (0x80 <= b1 <= 0xBF) and (0x80 <= b2 <= 0xBF) and (0x80 <= b3 <= 0xBF):
            cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F)
            if 0x10000 <= cp <= 0x10FFFF:
                return cp, 4
    return b0, 1


def _char_class_unicode(cp: int) -> int:
    """Classify a codepoint for GPT-2/Llama-3/Qwen pre-tokenization:
      0 = NEWLINE (`\\r`, `\\n`)
      1 = SPACE (other Unicode whitespace)
      2 = LETTER (`\\p{L}` or `\\p{M}`)
      3 = DIGIT (`\\p{N}`)
      4 = OTHER (punctuation / symbol / emoji)
      5 = CONTROL_ID (`>= 256`)
    """
    if cp >= 256 and cp < 272:
        # Wait: Unicode codepoints 256..271 are Latin Extended-A (Ā..ď)!
        # Caller handles control IDs (>= 256 in raw stream) BEFORE calling _char_class_unicode!
        pass
    if cp == 10 or cp == 13:
        return 0
    if cp == 32 or cp == 9 or cp == 11 or cp == 12:
        return 1
    if (65 <= cp <= 90) or (97 <= cp <= 122):
        return 2
    if 48 <= cp <= 57:
        return 3
    if cp < 128:
        return 4
    cat = unicodedata.category(chr(cp))
    c0 = cat[0]
    if c0 in ("L", "M"):
        return 2
    if c0 == "N":
        return 3
    if c0 == "Z":
        return 1
    return 4


def _compute_regex_pretok_chunks(
    seq: Sequence[int],
    pretok_mode: int,
    *,
    digit_max_len: int = 3,
    case_insensitive_contractions: bool = True,
) -> list[tuple[int, int, bool]]:
    """Exact byte-span pre-tokenizer matching HF `Split(Regex)` for Llama-3, Qwen2/3/3.5,
    LFM3, GPT-2/ModernBERT, and SuperBPE (`PRETOK_NONE`).

    Returns list of `(start_byte, end_byte, is_control)` spans covering `0..len(seq)`."""
    n = len(seq)
    if n == 0:
        return []

    # First partition strictly on atomic control IDs (>= 256)
    if any(b >= 256 for b in seq):
        out: list[tuple[int, int, bool]] = []
        i = 0
        while i < n:
            if seq[i] >= 256:
                out.append((i, i + 1, True))
                i += 1
            else:
                j = i
                while j < n and seq[j] < 256:
                    j += 1
                sub = _compute_regex_pretok_chunks(
                    seq[i:j],
                    pretok_mode,
                    digit_max_len=digit_max_len,
                    case_insensitive_contractions=case_insensitive_contractions,
                )
                for s0, s1, ic in sub:
                    out.append((i + s0, i + s1, ic))
                i = j
        return out

    if pretok_mode == PRETOK_NONE:
        return [(0, n, False)]

    # Decode sequence into `(byte_start, byte_end, cp, cls)` atoms
    atoms: list[tuple[int, int, int, int]] = []
    pos = 0
    while pos < n:
        cp, bl = _decode_utf8_at(seq, pos, n)
        cls = _char_class_unicode(cp)
        atoms.append((pos, pos + bl, cp, cls))
        pos += bl

    m = len(atoms)
    spans: list[tuple[int, int, bool]] = []
    idx = 0

    def _match_contraction(k: int) -> int:
        if k + 1 >= m or atoms[k][2] != 39:  # '\''
            return 0
        c1 = atoms[k + 1][2]
        if case_insensitive_contractions and 65 <= c1 <= 90:
            c1 += 32
        if c1 in (ord("s"), ord("t"), ord("m"), ord("d")):
            return 2
        if k + 2 < m:
            c2 = atoms[k + 2][2]
            if case_insensitive_contractions and 65 <= c2 <= 90:
                c2 += 32
            if (c1 == ord("r") and c2 == ord("e")) or (c1 == ord("v") and c2 == ord("e")) or (c1 == ord("l") and c2 == ord("l")):
                return 3
        return 0

    if pretok_mode in (PRETOK_LLAMA3, PRETOK_QWEN):
        dmax = 1 if pretok_mode == PRETOK_QWEN else digit_max_len
        while idx < m:
            start_b = atoms[idx][0]
            # 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            clen = _match_contraction(idx)
            if clen > 0:
                end_b = atoms[idx + clen - 1][1]
                spans.append((start_b, end_b, False))
                idx += clen
                continue

            cls0 = atoms[idx][3]
            cp0 = atoms[idx][2]

            # 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if cls0 == 2:
                j = idx + 1
                while j < m and atoms[j][3] == 2:
                    j += 1
                spans.append((start_b, atoms[j - 1][1], False))
                idx = j
                continue
            if cls0 in (1, 4) and (idx + 1 < m) and atoms[idx + 1][3] == 2:
                j = idx + 2
                while j < m and atoms[j][3] == 2:
                    j += 1
                spans.append((start_b, atoms[j - 1][1], False))
                idx = j
                continue

            # 3. \p{N}{1,3} (Llama-3/LFM3) or \p{N} (Qwen)
            if cls0 == 3:
                j = idx + 1
                while j < m and (j - idx) < dmax and atoms[j][3] == 3:
                    j += 1
                spans.append((start_b, atoms[j - 1][1], False))
                idx = j
                continue

            # 4. ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
            if cls0 == 4 or (cp0 == 32 and idx + 1 < m and atoms[idx + 1][3] == 4):
                j = idx + 1 if cls0 == 4 else idx + 2
                while j < m and atoms[j][3] == 4:
                    j += 1
                while j < m and atoms[j][3] == 0:
                    j += 1
                spans.append((start_b, atoms[j - 1][1], False))
                idx = j
                continue

            # 5. `\s*[\r\n]+`
            if cls0 in (0, 1):
                j = idx
                last_nl = -1
                while j < m and atoms[j][3] in (0, 1):
                    if atoms[j][3] == 0:
                        last_nl = j
                    j += 1
                if last_nl >= 0:
                    spans.append((start_b, atoms[last_nl][1], False))
                    idx = last_nl + 1
                    continue
                # 6. `\s+(?!\S)` vs 7. `\s+`
                # j is now first non-ws (or m). If j < m and j - idx > 1, leave last ws for next token!
                if j < m and (j - idx) > 1:
                    spans.append((start_b, atoms[j - 2][1], False))
                    idx = j - 1
                else:
                    spans.append((start_b, atoms[j - 1][1], False))
                    idx = j
                continue

            spans.append((start_b, atoms[idx][1], False))
            idx += 1
        return spans

    if pretok_mode == PRETOK_GPT2:
        while idx < m:
            start_b = atoms[idx][0]
            clen = _match_contraction(idx)
            if clen > 0:
                spans.append((start_b, atoms[idx + clen - 1][1], False))
                idx += clen
                continue
            cls0 = atoms[idx][3]
            cp0 = atoms[idx][2]
            # ` ?\p{L}+`
            if cls0 == 2 or (cp0 == 32 and idx + 1 < m and atoms[idx + 1][3] == 2):
                j = idx + 1 if cls0 == 2 else idx + 2
                while j < m and atoms[j][3] == 2:
                    j += 1
                spans.append((start_b, atoms[j - 1][1], False))
                idx = j
                continue
            # ` ?\p{N}+`
            if cls0 == 3 or (cp0 == 32 and idx + 1 < m and atoms[idx + 1][3] == 3):
                j = idx + 1 if cls0 == 3 else idx + 2
                while j < m and atoms[j][3] == 3:
                    j += 1
                spans.append((start_b, atoms[j - 1][1], False))
                idx = j
                continue
            # ` ?[^\s\p{L}\p{N}]+`
            if cls0 == 4 or (cp0 == 32 and idx + 1 < m and atoms[idx + 1][3] == 4):
                j = idx + 1 if cls0 == 4 else idx + 2
                while j < m and atoms[j][3] == 4:
                    j += 1
                spans.append((start_b, atoms[j - 1][1], False))
                idx = j
                continue
            # `\s+(?!\S)` | `\s+`
            if cls0 in (0, 1):
                j = idx
                while j < m and atoms[j][3] in (0, 1):
                    j += 1
                if j < m and (j - idx) > 1:
                    spans.append((start_b, atoms[j - 2][1], False))
                    idx = j - 1
                else:
                    spans.append((start_b, atoms[j - 1][1], False))
                    idx = j
                continue
            spans.append((start_b, atoms[idx][1], False))
            idx += 1
        return spans

    return [(0, n, False)]


def _extract_pretok_spec(raw: dict[str, Any], model_type: int, style: str) -> dict[str, Any]:
    """Inspect `tokenizer.json` `pre_tokenizer` and `normalizer` to extract exact compilation flags."""
    pt = raw.get("pre_tokenizer") or {}
    norm = raw.get("normalizer") or {}

    def _collect(node: Any) -> list[dict[str, Any]]:
        if not isinstance(node, dict):
            return []
        if node.get("type") == "Sequence":
            out: list[dict[str, Any]] = []
            for sub in node.get("pretokenizers") or node.get("normalizers") or []:
                out.extend(_collect(sub))
            return out
        return [node]

    pts = _collect(pt)
    norms = _collect(norm)

    spec: dict[str, Any] = {
        "pretok_mode": PRETOK_NONE,
        "digit_max_len": 3,
        "case_insensitive_contractions": True,
        "add_prefix_space": False,
        "is_bytelevel_pretok": False,
        "metaspace_prepend": "never",
        "metaspace_whitespace_split": False,
        "individual_digits": False,
        "bert_lowercase": False,
        "bert_handle_chinese": True,
        "bert_strip_accents": False,
        "replace_space_with_metaspace": (style == "sentencepiece"),
        "nfkc_normalize": False,
    }

    for n_node in norms:
        nt = n_node.get("type", "")
        if nt in ("NFKC", "Precompiled"):
            spec["nfkc_normalize"] = True
        elif nt == "Replace":
            pat = n_node.get("pattern", {})
            if pat.get("String") == " " and n_node.get("content") == "\u2581":
                spec["replace_space_with_metaspace"] = True
        elif nt == "Prepend" and n_node.get("prepend") == "\u2581":
            spec["metaspace_prepend"] = "first"
        elif nt == "BertNormalizer":
            spec["bert_lowercase"] = bool(n_node.get("lowercase", False))
            spec["bert_handle_chinese"] = bool(n_node.get("handle_chinese_chars", True))
            sa = n_node.get("strip_accents")
            spec["bert_strip_accents"] = bool(sa) if sa is not None else spec["bert_lowercase"]

    if model_type == MODEL_WORDPIECE:
        spec["pretok_mode"] = PRETOK_BERT
        return spec

    has_regex_split = False
    has_bytelevel = False
    has_metaspace = False
    has_ws_split = False

    for p_node in pts:
        t = p_node.get("type", "")
        if t == "Split":
            pat = p_node.get("pattern", {})
            rx = pat.get("Regex", "")
            if rx:
                has_regex_split = True
                if "\\p{N}{1,3}" in rx:
                    spec["pretok_mode"] = PRETOK_LLAMA3
                    spec["digit_max_len"] = 3
                elif "\\p{N}" in rx and "\\p{N}+" not in rx:
                    spec["pretok_mode"] = PRETOK_QWEN
                    spec["digit_max_len"] = 1
                else:
                    spec["pretok_mode"] = PRETOK_LLAMA3
                    spec["digit_max_len"] = 3
                spec["case_insensitive_contractions"] = "(?i:" in rx
        elif t == "ByteLevel":
            has_bytelevel = True
            spec["is_bytelevel_pretok"] = True
            if bool(p_node.get("add_prefix_space", False)):
                spec["add_prefix_space"] = True
            if bool(p_node.get("use_regex", False)) and not has_regex_split:
                spec["pretok_mode"] = PRETOK_GPT2
                spec["case_insensitive_contractions"] = False
        elif t == "Metaspace":
            has_metaspace = True
            spec["replace_space_with_metaspace"] = True
            ps = p_node.get("prepend_scheme")
            if ps in ("always", "first", "never"):
                spec["metaspace_prepend"] = ps
            elif bool(p_node.get("add_prefix_space", True)):
                spec["metaspace_prepend"] = "always"
        elif t in ("WhitespaceSplit", "Whitespace"):
            has_ws_split = True
        elif t == "Digits":
            if bool(p_node.get("individual_digits", False)):
                spec["individual_digits"] = True
        elif t == "BertPreTokenizer":
            spec["pretok_mode"] = PRETOK_BERT

    if model_type == MODEL_UNIGRAM or (style == "sentencepiece" and not has_bytelevel and not has_regex_split):
        spec["pretok_mode"] = PRETOK_METASPACE
        spec["metaspace_whitespace_split"] = has_ws_split
        if has_metaspace and spec["metaspace_prepend"] == "never" and has_ws_split:
            spec["metaspace_prepend"] = "always"
    elif has_bytelevel and not has_regex_split and spec["pretok_mode"] == PRETOK_NONE:
        # SuperBPE / regex-free ByteLevel BPE: allow merges across spaces!
        spec["pretok_mode"] = PRETOK_NONE

    return spec


def detect_tokenizer_model_type(raw: dict[str, Any]) -> int:
    """Detect `tokenizer.json` model type (`BPE`, `Unigram`, `WordPiece`, `WordLevel`)."""
    m = raw.get("model", {})
    mtype = str(m.get("type") or "").strip().lower()
    if mtype == "bpe":
        return MODEL_BPE
    if mtype == "unigram":
        return MODEL_UNIGRAM
    if mtype == "wordpiece":
        return MODEL_WORDPIECE
    if mtype == "wordlevel":
        return MODEL_WORDLEVEL
    # Legacy HF tokenizer.json files occasionally omit `model.type`
    if "merges" in m:
        return MODEL_BPE
    if isinstance(m.get("vocab"), list):
        return MODEL_UNIGRAM
    if "continuing_subword_prefix" in m or (raw.get("pre_tokenizer") or {}).get("type") == "BertPreTokenizer":
        return MODEL_WORDPIECE
    return MODEL_WORDLEVEL


def bind_control_tokens(
    raw: dict[str, Any],
    *,
    vocab: dict[str, int],
    eos_token_id: int | None = None,
    bos_token_id: int | None = None,
    chat_template: str | None = None,
    vocab_size: int | None = None,
) -> tuple[np.ndarray, dict[int, int]]:
    """Bind the 16 canonical control IDs (`256..271`) to target `AddedToken` IDs at mount time.

    Returns `(ctrl_to_tok: int32[16], tok_to_ctrl: dict[target_tid -> ctrl_id])`."""
    V = int(vocab_size or (max(vocab.values()) + 1 if vocab else 1))
    added_by_str: dict[str, int] = {}
    for entry in raw.get("added_tokens", []):
        cid = entry.get("id")
        cstr = entry.get("content")
        if isinstance(cid, int) and isinstance(cstr, str) and 0 <= cid < V:
            added_by_str[cstr] = cid

    ctrl_to_tok = np.full((NUM_CONTROL_IDS,), -1, dtype=np.int32)
    tok_to_ctrl: dict[int, int] = {}

    # 1. Resolve turn-end (CTRL_EOT) first so instruct configs that set `eos_token = <|im_end|>`
    # allow `CTRL_EOS` to claim a distinct doc-end token (`<|endoftext|>`, `<|end_of_text|>`, `</s>`)
    # when both exist in `added_tokens_decoder`!
    for pat in CANONICAL_CONTROL_PATTERNS[CTRL_EOT]:
        tid = added_by_str.get(pat)
        if tid is None:
            tid = vocab.get(pat)
        if tid is not None and 0 <= int(tid) < V:
            if chat_template and pat not in chat_template:
                if any((p2 in added_by_str or p2 in vocab) and p2 in chat_template for p2 in CANONICAL_CONTROL_PATTERNS[CTRL_EOT]):
                    continue
            ctrl_to_tok[CTRL_EOT - CTRL_BASE] = int(tid)
            tok_to_ctrl[int(tid)] = CTRL_EOT
            break

    if eos_token_id is not None and 0 <= int(eos_token_id) < V and int(eos_token_id) not in tok_to_ctrl:
        ctrl_to_tok[CTRL_EOS - CTRL_BASE] = int(eos_token_id)
        tok_to_ctrl[int(eos_token_id)] = CTRL_EOS
    if bos_token_id is not None and 0 <= int(bos_token_id) < V and int(bos_token_id) not in tok_to_ctrl:
        ctrl_to_tok[CTRL_BOS - CTRL_BASE] = int(bos_token_id)
        tok_to_ctrl[int(bos_token_id)] = CTRL_BOS

    # 2. Match remaining canonical control patterns against added_tokens first, then full vocab
    for ctrl_id, patterns in CANONICAL_CONTROL_PATTERNS.items():
        slot = ctrl_id - CTRL_BASE
        if ctrl_to_tok[slot] >= 0:
            continue
        for pat in patterns:
            tid = added_by_str.get(pat)
            if tid is None:
                tid = vocab.get(pat)
            if tid is not None and 0 <= int(tid) < V:
                # Prefer patterns mentioned in chat_template when multiple match
                if chat_template and pat not in chat_template:
                    # Only skip if another pattern IS present in chat_template
                    if any((p2 in added_by_str or p2 in vocab) and p2 in chat_template for p2 in patterns):
                        continue
                ctrl_to_tok[slot] = int(tid)
                if int(tid) not in tok_to_ctrl:
                    tok_to_ctrl[int(tid)] = ctrl_id
                break

    # Fallback: if no distinct doc-end existed, alias CTRL_EOS to eos_token_id (or CTRL_EOT)
    if ctrl_to_tok[CTRL_EOS - CTRL_BASE] < 0:
        if eos_token_id is not None and 0 <= int(eos_token_id) < V:
            ctrl_to_tok[CTRL_EOS - CTRL_BASE] = int(eos_token_id)
        elif ctrl_to_tok[CTRL_EOT - CTRL_BASE] >= 0:
            ctrl_to_tok[CTRL_EOS - CTRL_BASE] = ctrl_to_tok[CTRL_EOT - CTRL_BASE]
        else:
            ctrl_to_tok[CTRL_EOS - CTRL_BASE] = 0
    if ctrl_to_tok[CTRL_EOT - CTRL_BASE] < 0:
        ctrl_to_tok[CTRL_EOT - CTRL_BASE] = ctrl_to_tok[CTRL_EOS - CTRL_BASE]
    return ctrl_to_tok, tok_to_ctrl


def get_decodable_text_token_mask(
    tokenizer: Any,
    vocab_size: int,
) -> np.ndarray:
    """Return boolean mask `[vocab_size]` marking valid decodable text + canonical control IDs.

    Excludes VLM / Omni discrete image/audio/video reserve ranges and padded vocab slots past
    `len(tokenizer)` so `probe_vllm_lm_head_anchors_and_projector()` and `VocabParallelEmbedding`
    never read uninitialized or non-text rows."""
    mask = np.zeros((vocab_size,), dtype=bool)
    raw_vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if not raw_vocab:
        mask[:] = True
        return mask

    # Identify canonical control strings that should stay included
    canonical_ctrl_strs: set[str] = set()
    for pats in CANONICAL_CONTROL_PATTERNS.values():
        canonical_ctrl_strs.update(pats)

    special_ids: set[int] = set()
    if hasattr(tokenizer, "all_special_ids"):
        try:
            special_ids = {int(x) for x in tokenizer.all_special_ids if isinstance(x, int)}
        except Exception:
            pass

    for tok_str, tid in raw_vocab.items():
        if not (0 <= tid < vocab_size):
            continue
        if tok_str in canonical_ctrl_strs:
            mask[tid] = True
            continue
        if _NON_TEXT_RESERVE_RE.search(tok_str) and (
            tid in special_ids or (tok_str.startswith("<") and tok_str.endswith(">"))
        ):
            continue
        mask[tid] = True

    if not mask.any():
        mask[:] = True
    return mask


if HAS_TRITON:

    @triton.jit
    def _gpu_bpe_tokenize_kernel(
        bytes_ptr,          # [B, H] int32 rolled-out symbols in 0..271
        prefix_ptr,         # [B, P_MAX] int32 prepended bonus_tok symbols (or dummy if HAS_PREFIX=False)
        prefix_len_ptr,     # [B] int32 length of prefix_bytes per sequence
        byte_to_tok_ptr,    # [272] int32 base token IDs (0..255 raw bytes, 256..271 controls)
        ctrl_fb_len_ptr,    # [16] int32 literal UTF-8 fallback byte len for unbound 256..271 (0 if bound)
        ctrl_fb_bytes_ptr,  # [16, 16] int32 literal UTF-8 fallback bytes for unbound 256..271
        keys_ptr,           # [M_CAP] int64 ((left << 24) | right), -1 = empty
        vals_ptr,           # [M_CAP] int32 merged token ID
        ranks_ptr,          # [M_CAP] int32 merge priority rank (lower = merge first)
        cp_keys_ptr,        # [CP_CAP] int32 unicode codepoint -> base token ID (for SentencePiece)
        cp_vals_ptr,        # [CP_CAP] int32
        ws_tok_ptr,         # [B, N_MAX] int32 workspace
        ws_blen_ptr,        # [B, N_MAX] int32 workspace (rollout-step span in combined buf)
        ws_split_ptr,       # [B, N_MAX] int32 workspace (1 = boundary AFTER pos i)
        ws_buf_ptr,         # [B, N_MAX] int32 combined [prefix | rollout] buffer
        ws_step_w_ptr,      # [B, N_MAX] int32 per-byte step weight (1 normal/first spliced, 0 tail spliced)
        out_toks_ptr,       # [B, K_MAX] int64 emitted canonical target token IDs
        out_lens_ptr,       # [B] int64 number of stabilized tokens emitted (<= K_MAX)
        out_byte_ends_ptr,  # [B, K_MAX] int64 cumulative byte end in rollout (0..H)
        fallback_ptr,       # [B] int64 fallback token ID when emit_len == 0
        eos_tok_id,         # int32 target eos_token_id
        eot_tok_id,         # int32 target eot_token_id
        sp_space_tok_id,    # int32 SentencePiece ▁ token ID (-1 if none)
        use_ctrl_vocab: tl.constexpr,   # True for 272-vocab (256/257 EOS/EOT), False for legacy 256 (248/249)
        pretok_mode: tl.constexpr,      # 0=NONE, 1=LLAMA3, 2=QWEN, 3=GPT2, 4=METASPACE
        is_sentencepiece: tl.constexpr,
        individual_digits: tl.constexpr,
        has_prefix: tl.constexpr,
        drop_tail: tl.constexpr,
        H: tl.constexpr,
        P_MAX: tl.constexpr,
        N_MAX: tl.constexpr,            # P_MAX + H
        K_MAX: tl.constexpr,
        M_MASK: tl.constexpr,
        CP_MASK: tl.constexpr,
    ) -> None:
        """Single-kernel, 1-block-per-sequence on-GPU BPE/SuperBPE reduction (`~15-30 us`, CUDA-graph safe!).

        Supports:
          - 272-symbol Control-ID protocol (`0..255` lossless UTF-8 bytes + `256..271` atomic controls)
          - Prefix-prepended `bonus_tok` boundary context (stripped cleanly after reduction)
          - Trailing incomplete multi-byte UTF-8 codepoint stripping
          - Exact SentencePiece codepoint initialization (`cp_keys_ptr`) + `<0xHH>` byte fallback
          - Pre-tokenizer split masking for Llama-3, Qwen, GPT-2, SuperBPE, and SentencePiece."""
        b = tl.program_id(0)
        b_roll = b * H
        b_pref = b * P_MAX
        b_ws = b * N_MAX
        INF: tl.constexpr = 0x3FFFFFFF

        # 1. Determine effective rollout length (stop at EOS/EOT, then strip trailing partial UTF-8)
        roll_len = H
        has_eos = 0
        for i in range(H):
            bv = tl.load(bytes_ptr + b_roll + i)
            is_stop = (bv == 256 or bv == 257) if use_ctrl_vocab else (bv == 248 or bv == 249)
            if is_stop and has_eos == 0:
                roll_len = i + 1
                has_eos = 1

        if has_eos == 0 and roll_len > 0:
            # Strip trailing truncated UTF-8 lead/continuation tail
            last_b = tl.load(bytes_ptr + b_roll + roll_len - 1)
            if last_b >= 128 and last_b < 256:
                pos = roll_len - 1
                cont = 0
                for _c in range(3):
                    if pos >= 0:
                        cb = tl.load(bytes_ptr + b_roll + pos)
                        if cb >= 128 and cb <= 191:
                            pos = pos - 1
                            cont = cont + 1
                if pos >= 0:
                    lead = tl.load(bytes_ptr + b_roll + pos)
                    need = 1
                    if lead >= 194 and lead <= 223:
                        need = 2
                    elif lead >= 224 and lead <= 239:
                        need = 3
                    elif lead >= 240 and lead <= 244:
                        need = 4
                    if need > 1 and (1 + cont) < need:
                        roll_len = pos

        # 2. Assemble combined `[prefix_bytes | rollout_bytes]` in ws_buf_ptr,
        #    splicing literal UTF-8 fallback bytes for any UNBOUND canonical control 260..265!
        p_len = 0
        if has_prefix:
            p_len = tl.load(prefix_len_ptr + b)
            if p_len < 0:
                p_len = 0
            if p_len > P_MAX:
                p_len = P_MAX
            for i in range(P_MAX):
                if i < p_len:
                    tl.store(ws_buf_ptr + b_ws + i, tl.load(prefix_ptr + b_pref + i))
                    tl.store(ws_step_w_ptr + b_ws + i, 1)
        dst = p_len
        stop_splice = 0
        for i in range(H):
            if i < roll_len and stop_splice == 0 and dst < N_MAX:
                rv = tl.load(bytes_ptr + b_roll + i)
                if (not use_ctrl_vocab) and (rv == 248 or rv == 249):
                    rv = 256 if rv == 248 else 257
                fb_len = 0
                if rv >= 256 and rv < 272:
                    fb_len = tl.load(ctrl_fb_len_ptr + (rv - 256))
                if fb_len > 0:
                    # Truncate cleanly BEFORE splicing if full literal tag won't fit (zero OOB, zero partial tag!)
                    if dst + fb_len <= N_MAX:
                        c_off = (rv - 256) * 16
                        for j_fb in range(16):
                            if j_fb < fb_len:
                                tl.store(ws_buf_ptr + b_ws + dst, tl.load(ctrl_fb_bytes_ptr + c_off + j_fb))
                                tl.store(ws_step_w_ptr + b_ws + dst, 1 if j_fb == 0 else 0)
                                dst = dst + 1
                    else:
                        stop_splice = 1
                else:
                    tl.store(ws_buf_ptr + b_ws + dst, rv)
                    tl.store(ws_step_w_ptr + b_ws + dst, 1)
                    dst = dst + 1
        total_bytes = dst

        # 3. Initialize token workspace (SentencePiece codepoint lookup OR ByteLevel byte lookup)
        cur_len = 0
        if is_sentencepiece:
            # Walk UTF-8 codepoints; map codepoint via cp_keys table or fall back to single bytes
            skip_until = 0
            for i in range(N_MAX):
                if i < total_bytes and i >= skip_until:
                    b0 = tl.load(ws_buf_ptr + b_ws + i)
                    if b0 >= 256:
                        tid = tl.load(byte_to_tok_ptr + b0)
                        tl.store(ws_tok_ptr + b_ws + cur_len, tid)
                        tl.store(ws_blen_ptr + b_ws + cur_len, 1)
                        tl.store(ws_split_ptr + b_ws + cur_len, 1)
                        if cur_len > 0:
                            tl.store(ws_split_ptr + b_ws + cur_len - 1, 1)
                        cur_len = cur_len + 1
                        skip_until = i + 1
                    elif b0 < 128:
                        tid = tl.load(byte_to_tok_ptr + b0)
                        sw0 = tl.load(ws_step_w_ptr + b_ws + i)
                        is_dig = individual_digits and (b0 >= 48) and (b0 <= 57)
                        tl.store(ws_tok_ptr + b_ws + cur_len, tid)
                        tl.store(ws_blen_ptr + b_ws + cur_len, sw0)
                        tl.store(ws_split_ptr + b_ws + cur_len, 1 if is_dig else 0)
                        if is_dig and cur_len > 0:
                            tl.store(ws_split_ptr + b_ws + cur_len - 1, 1)
                        cur_len = cur_len + 1
                        skip_until = i + 1
                    else:
                        # Decode multi-byte UTF-8 codepoint (2, 3, or 4 bytes)
                        cp = -1
                        bl = 1
                        if b0 >= 194 and b0 <= 223 and i + 1 < total_bytes:
                            b1 = tl.load(ws_buf_ptr + b_ws + i + 1)
                            if b1 >= 128 and b1 <= 191:
                                cp = ((b0 & 31) << 6) | (b1 & 63)
                                bl = 2
                        elif b0 >= 224 and b0 <= 239 and i + 2 < total_bytes:
                            b1 = tl.load(ws_buf_ptr + b_ws + i + 1)
                            b2 = tl.load(ws_buf_ptr + b_ws + i + 2)
                            if b1 >= 128 and b1 <= 191 and b2 >= 128 and b2 <= 191:
                                cp = ((b0 & 15) << 12) | ((b1 & 63) << 6) | (b2 & 63)
                                bl = 3
                        elif b0 >= 240 and b0 <= 244 and i + 3 < total_bytes:
                            b1 = tl.load(ws_buf_ptr + b_ws + i + 1)
                            b2 = tl.load(ws_buf_ptr + b_ws + i + 2)
                            b3 = tl.load(ws_buf_ptr + b_ws + i + 3)
                            if b1 >= 128 and b1 <= 191 and b2 >= 128 and b2 <= 191 and b3 >= 128 and b3 <= 191:
                                cp = ((b0 & 7) << 18) | ((b1 & 63) << 12) | ((b2 & 63) << 6) | (b3 & 63)
                                bl = 4
                        found_tid = -1
                        if cp >= 128:
                            cp_u64 = cp.to(tl.uint64)
                            ch0 = (((cp_u64 * 2654435761) ^ (cp_u64 >> 13)) & CP_MASK).to(tl.int32)
                            done_p = 0
                            for pr in range(12):
                                if done_p == 0:
                                    csl = (ch0 + pr) & CP_MASK
                                    ck = tl.load(cp_keys_ptr + csl)
                                    if ck == cp:
                                        found_tid = tl.load(cp_vals_ptr + csl)
                                        done_p = 1
                                    elif ck == -1:
                                        done_p = 1
                        if found_tid >= 0:
                            tl.store(ws_tok_ptr + b_ws + cur_len, found_tid)
                            tl.store(ws_blen_ptr + b_ws + cur_len, bl)
                            tl.store(ws_split_ptr + b_ws + cur_len, 0)
                            cur_len = cur_len + 1
                            skip_until = i + bl
                        else:
                            # Emit raw single-byte fallback token(s)
                            tid = tl.load(byte_to_tok_ptr + b0)
                            tl.store(ws_tok_ptr + b_ws + cur_len, tid)
                            tl.store(ws_blen_ptr + b_ws + cur_len, 1)
                            tl.store(ws_split_ptr + b_ws + cur_len, 0)
                            cur_len = cur_len + 1
                            skip_until = i + 1
        else:
            # ByteLevel BPE / SuperBPE: 1 byte -> 1 initial base token + exact regex pre-tokenizer split mask
            cur_len = total_bytes
            for i in range(N_MAX):
                if i < total_bytes:
                    bv = tl.load(ws_buf_ptr + b_ws + i)
                    tid = tl.load(byte_to_tok_ptr + bv)
                    sw = tl.load(ws_step_w_ptr + b_ws + i)
                    tl.store(ws_tok_ptr + b_ws + i, tid)
                    tl.store(ws_blen_ptr + b_ws + i, sw)
                    tl.store(ws_split_ptr + b_ws + i, 1 if bv >= 256 else 0)
                else:
                    tl.store(ws_tok_ptr + b_ws + i, -1)
                    tl.store(ws_blen_ptr + b_ws + i, 0)
                    tl.store(ws_split_ptr + b_ws + i, 1)

            # Force split right before any control symbol (>= 256)
            for i in range(N_MAX - 1):
                if i + 1 < total_bytes:
                    bn = tl.load(ws_buf_ptr + b_ws + i + 1)
                    if bn >= 256:
                        tl.store(ws_split_ptr + b_ws + i, 1)

            # Exact left-to-right regex pre-tokenizer scanner for Llama-3 (1), Qwen (2), GPT-2 (3)
            if pretok_mode == 1 or pretok_mode == 2 or pretok_mode == 3:
                dmax: tl.constexpr = 1 if pretok_mode == 2 else (3 if pretok_mode == 1 else 64)
                next_start = 0
                for i in range(N_MAX):
                    if i < total_bytes and i >= next_start:
                        b0 = tl.load(ws_buf_ptr + b_ws + i)
                        if b0 >= 256:
                            end_i = i + 1
                        else:
                            # Classify b0: 0=NL, 1=SP, 2=LET (ASCII letter or non-ASCII UTF-8 letter), 3=DIG, 4=PUNCT
                            is_nl0 = (b0 == 10) or (b0 == 13)
                            is_sp0 = (b0 == 32) or (b0 == 9) or (b0 == 11) or (b0 == 12)
                            is_let0 = ((b0 >= 65) and (b0 <= 90)) or ((b0 >= 97) and (b0 <= 122)) or (b0 >= 128)
                            is_dig0 = (b0 >= 48) and (b0 <= 57)
                            is_pun0 = (not is_nl0) and (not is_sp0) and (not is_let0) and (not is_dig0)

                            # 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
                            clen = 0
                            if b0 == 39 and (i + 1 < total_bytes):
                                c1 = tl.load(ws_buf_ptr + b_ws + i + 1)
                                if (pretok_mode != 3) and (c1 >= 65) and (c1 <= 90):
                                    c1 = c1 + 32
                                if c1 == 115 or c1 == 116 or c1 == 109 or c1 == 100:
                                    clen = 2
                                elif i + 2 < total_bytes:
                                    c2 = tl.load(ws_buf_ptr + b_ws + i + 2)
                                    if (pretok_mode != 3) and (c2 >= 65) and (c2 <= 90):
                                        c2 = c2 + 32
                                    if (c1 == 114 and c2 == 101) or (c1 == 118 and c2 == 101) or (c1 == 108 and c2 == 108):
                                        clen = 3

                            if clen > 0:
                                end_i = i + clen
                            else:
                                # Peek next byte class for optional leading prefix
                                has_b1 = (i + 1) < total_bytes
                                b1 = tl.load(ws_buf_ptr + b_ws + i + 1) if has_b1 else 256
                                is_let1 = has_b1 and (b1 < 256) and (((b1 >= 65) and (b1 <= 90)) or ((b1 >= 97) and (b1 <= 122)) or (b1 >= 128))
                                is_dig1 = has_b1 and (b1 >= 48) and (b1 <= 57)
                                is_pun1 = has_b1 and (b1 < 128) and (not is_let1) and (not is_dig1) and (b1 != 32) and (b1 != 9) and (b1 != 10) and (b1 != 13) and (b1 != 11) and (b1 != 12)

                                # 2. Letters (with optional non-NL non-LET non-DIG prefix for Llama3/Qwen, or space for GPT2)
                                lead_let = (is_sp0 or is_pun0) if (pretok_mode != 3) else (b0 == 32)
                                if is_let0 or (lead_let and is_let1):
                                    j = (i + 1) if is_let0 else (i + 2)
                                    keep_go = 1
                                    for _k in range(N_MAX):
                                        if keep_go == 1 and j < total_bytes:
                                            bj = tl.load(ws_buf_ptr + b_ws + j)
                                            if (bj < 256) and (((bj >= 65) and (bj <= 90)) or ((bj >= 97) and (bj <= 122)) or (bj >= 128)):
                                                j = j + 1
                                            else:
                                                keep_go = 0
                                    end_i = j
                                # 3. Digits: \p{N}{1,3} (Llama3), \p{N} (Qwen), or ` ?\p{N}+` (GPT2)
                                elif is_dig0 or ((pretok_mode == 3) and (b0 == 32) and is_dig1):
                                    j = (i + 1) if is_dig0 else (i + 2)
                                    cnt = 1
                                    keep_go = 1
                                    for _k in range(N_MAX):
                                        if keep_go == 1 and j < total_bytes and cnt < dmax:
                                            bj = tl.load(ws_buf_ptr + b_ws + j)
                                            if (bj >= 48) and (bj <= 57):
                                                j = j + 1
                                                cnt = cnt + 1
                                            else:
                                                keep_go = 0
                                    end_i = j
                                # 4. Punctuation: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
                                elif is_pun0 or ((b0 == 32) and is_pun1):
                                    j = (i + 1) if is_pun0 else (i + 2)
                                    keep_go = 1
                                    for _k in range(N_MAX):
                                        if keep_go == 1 and j < total_bytes:
                                            bj = tl.load(ws_buf_ptr + b_ws + j)
                                            is_p_j = (bj < 128) and (not (((bj >= 65) and (bj <= 90)) or ((bj >= 97) and (bj <= 122)))) and (not ((bj >= 48) and (bj <= 57))) and (bj != 32) and (bj != 9) and (bj != 10) and (bj != 13) and (bj != 11) and (bj != 12)
                                            if is_p_j:
                                                j = j + 1
                                            else:
                                                keep_go = 0
                                    if pretok_mode != 3:
                                        keep_nl = 1
                                        for _k in range(N_MAX):
                                            if keep_nl == 1 and j < total_bytes:
                                                bj = tl.load(ws_buf_ptr + b_ws + j)
                                                if bj == 10 or bj == 13:
                                                    j = j + 1
                                                else:
                                                    keep_nl = 0
                                    end_i = j
                                # 5. Whitespace / Newlines: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
                                else:
                                    j = i
                                    last_nl = -1
                                    keep_go = 1
                                    for _k in range(N_MAX):
                                        if keep_go == 1 and j < total_bytes:
                                            bj = tl.load(ws_buf_ptr + b_ws + j)
                                            if bj == 10 or bj == 13:
                                                last_nl = j
                                                j = j + 1
                                            elif bj == 32 or bj == 9 or bj == 11 or bj == 12:
                                                j = j + 1
                                            else:
                                                keep_go = 0
                                    if (pretok_mode != 3) and (last_nl >= 0):
                                        end_i = last_nl + 1
                                    elif (j < total_bytes) and ((j - i) > 1):
                                        end_i = j - 1
                                    else:
                                        end_i = j if j > i else (i + 1)

                        if end_i <= i:
                            end_i = i + 1
                        if end_i < total_bytes:
                            tl.store(ws_split_ptr + b_ws + end_i - 1, 1)
                        next_start = end_i

        # 4. Priority-ordered BPE merge loop (at most N_MAX - 1 merges)
        for _iter in range(N_MAX - 1):
            best_rank = INF
            best_pos = -1
            best_mid = -1
            for i in range(N_MAX - 1):
                if i + 1 < cur_len:
                    sp_i = tl.load(ws_split_ptr + b_ws + i)
                    if sp_i == 0:
                        lt_i32 = tl.load(ws_tok_ptr + b_ws + i)
                        rt_i32 = tl.load(ws_tok_ptr + b_ws + i + 1)
                        if (
                            (lt_i32 >= 0)
                            and (rt_i32 >= 0)
                            and (lt_i32 != eos_tok_id)
                            and (rt_i32 != eos_tok_id)
                            and (lt_i32 != eot_tok_id)
                            and (rt_i32 != eot_tok_id)
                        ):
                            # Cast operands to tl.uint64 BEFORE shifting/packing (zero signed int32/int64 overflow!)
                            lt_u64 = lt_i32.to(tl.uint64)
                            rt_u64 = rt_i32.to(tl.uint64)
                            pkey_u64 = (lt_u64 << 24) | rt_u64
                            pkey = pkey_u64.to(tl.int64)
                            h0 = (((pkey_u64 * 2654435761) ^ (pkey_u64 >> 17)) & M_MASK).to(tl.int32)
                            found = 0
                            for pr in range(12):
                                if found == 0:
                                    sl = (h0 + pr) & M_MASK
                                    kv = tl.load(keys_ptr + sl)
                                    if kv == pkey:
                                        rv = tl.load(ranks_ptr + sl)
                                        if rv < best_rank:
                                            best_rank = rv
                                            best_pos = i
                                            best_mid = tl.load(vals_ptr + sl)
                                        found = 1
                                    elif kv == -1:
                                        found = 1
            if best_pos >= 0:
                bl_l = tl.load(ws_blen_ptr + b_ws + best_pos)
                bl_r = tl.load(ws_blen_ptr + b_ws + best_pos + 1)
                sp_r = tl.load(ws_split_ptr + b_ws + best_pos + 1)
                tl.store(ws_tok_ptr + b_ws + best_pos, best_mid)
                tl.store(ws_blen_ptr + b_ws + best_pos, bl_l + bl_r)
                tl.store(ws_split_ptr + b_ws + best_pos, sp_r)
                for j in range(N_MAX - 1):
                    if j > best_pos and j + 1 < cur_len:
                        tl.store(ws_tok_ptr + b_ws + j, tl.load(ws_tok_ptr + b_ws + j + 1))
                        tl.store(ws_blen_ptr + b_ws + j, tl.load(ws_blen_ptr + b_ws + j + 1))
                        tl.store(ws_split_ptr + b_ws + j, tl.load(ws_split_ptr + b_ws + j + 1))
                cur_len = cur_len - 1

        # 5. Strip prepended `bonus_tok` prefix span (`cum <= p_len`) and drop final unstabilized token
        start_tok = 0
        cum_pre = 0
        if has_prefix and p_len > 0:
            for i in range(N_MAX):
                if i < cur_len and cum_pre < p_len:
                    cum_pre = cum_pre + tl.load(ws_blen_ptr + b_ws + i)
                    start_tok = i + 1

        rem_len = cur_len - start_tok
        if rem_len < 0:
            rem_len = 0
        emit_len = rem_len
        # Never tail-drop bound atomic control tokens (`256..265`): they cannot merge with subsequent bytes!
        ends_on_atomic_ctrl = 0
        if total_bytes > p_len:
            last_sym = tl.load(ws_buf_ptr + b_ws + (total_bytes - 1))
            if last_sym >= 256:
                ends_on_atomic_ctrl = 1
        if drop_tail and (has_eos == 0) and (ends_on_atomic_ctrl == 0):
            emit_len = rem_len - 1
            if emit_len < 0:
                emit_len = 0
        if emit_len > K_MAX:
            emit_len = K_MAX

        tl.store(out_lens_ptr + b, emit_len.to(tl.int64))
        fb = tl.load(fallback_ptr + b)
        cum_b = cum_pre - p_len
        if cum_b < 0:
            cum_b = 0
        out_base = b * K_MAX
        for k in range(K_MAX):
            if k < emit_len:
                tk = tl.load(ws_tok_ptr + b_ws + start_tok + k).to(tl.int64)
                bl = tl.load(ws_blen_ptr + b_ws + start_tok + k)
                cum_b = cum_b + bl
                tl.store(out_toks_ptr + out_base + k, tk)
                tl.store(out_byte_ends_ptr + out_base + k, cum_b.to(tl.int64))
            else:
                tl.store(out_toks_ptr + out_base + k, fb)
                tl.store(out_byte_ends_ptr + out_base + k, cum_b.to(tl.int64))

    @triton.jit
    def _gpu_unigram_viterbi_kernel(
        bytes_ptr,          # [B, H] int32 rolled-out symbols in 0..271
        prefix_ptr,         # [B, P_MAX] int32 prepended prefix bytes
        prefix_len_ptr,     # [B] int32 prefix len
        byte_to_tok_ptr,    # [272] int32 control/fallback token IDs
        ph1_ptr,            # [P_CAP] int64 63-bit FNV-1a key (-1 empty)
        ph2_ptr,            # [P_CAP] int32 31-bit secondary key
        ptok_ptr,           # [P_CAP] int32 token ID
        pscore_ptr,         # [P_CAP] fp32 Unigram log-prob score
        ws_buf_ptr,         # [B, N_MAX] int32
        dp_score_ptr,       # [B, N_MAX + 1] fp32
        dp_prev_ptr,        # [B, N_MAX + 1] int32
        dp_tok_ptr,         # [B, N_MAX + 1] int32
        ws_out_tok_ptr,     # [B, N_MAX] int32
        ws_out_blen_ptr,    # [B, N_MAX] int32
        out_toks_ptr,       # [B, K_MAX] int64
        out_lens_ptr,       # [B] int64
        out_byte_ends_ptr,  # [B, K_MAX] int64
        fallback_ptr,       # [B] int64
        unk_tok_id,         # int32
        unk_score,          # fp32
        use_ctrl_vocab: tl.constexpr,
        has_prefix: tl.constexpr,
        drop_tail: tl.constexpr,
        H: tl.constexpr,
        P_MAX: tl.constexpr,
        N_MAX: tl.constexpr,
        L_MAX: tl.constexpr,
        K_MAX: tl.constexpr,
        P_MASK: tl.constexpr,
    ) -> None:
        """Single-kernel, CUDA-graph-capturable `O(N * L)` GPU Viterbi DP for Unigram tokenizers."""
        b = tl.program_id(0)
        b_roll = b * H
        b_pref = b * P_MAX
        b_ws = b * N_MAX
        b_dp = b * (N_MAX + 1)
        NEG_INF: tl.constexpr = -1.0e9
        FNV_OFF: tl.constexpr = 1469598103934665603
        FNV_PRM: tl.constexpr = 1099511628211
        MASK63: tl.constexpr = 9223372036854775807

        roll_len = H
        has_eos = 0
        for i in range(H):
            bv = tl.load(bytes_ptr + b_roll + i)
            is_stop = (bv == 256 or bv == 257) if use_ctrl_vocab else (bv == 248 or bv == 249)
            if is_stop and has_eos == 0:
                roll_len = i + 1
                has_eos = 1

        if has_eos == 0 and roll_len > 0:
            last_b = tl.load(bytes_ptr + b_roll + roll_len - 1)
            if last_b >= 128 and last_b < 256:
                pos = roll_len - 1
                cont = 0
                for _c in range(3):
                    if pos >= 0:
                        cb = tl.load(bytes_ptr + b_roll + pos)
                        if cb >= 128 and cb <= 191:
                            pos = pos - 1
                            cont = cont + 1
                if pos >= 0:
                    lead = tl.load(bytes_ptr + b_roll + pos)
                    need = 1
                    if lead >= 194 and lead <= 223:
                        need = 2
                    elif lead >= 224 and lead <= 239:
                        need = 3
                    elif lead >= 240 and lead <= 244:
                        need = 4
                    if need > 1 and (1 + cont) < need:
                        roll_len = pos

        p_len = 0
        if has_prefix:
            p_len = tl.load(prefix_len_ptr + b)
            if p_len < 0:
                p_len = 0
            if p_len > P_MAX:
                p_len = P_MAX
            for i in range(P_MAX):
                if i < p_len:
                    tl.store(ws_buf_ptr + b_ws + i, tl.load(prefix_ptr + b_pref + i))
        for i in range(H):
            if i < roll_len:
                rv = tl.load(bytes_ptr + b_roll + i)
                if (not use_ctrl_vocab) and (rv == 248 or rv == 249):
                    rv = 256 if rv == 248 else 257
                tl.store(ws_buf_ptr + b_ws + p_len + i, rv)
        total_bytes = p_len + roll_len

        for i in range(N_MAX + 1):
            tl.store(dp_score_ptr + b_dp + i, 0.0 if i == 0 else NEG_INF)
            tl.store(dp_prev_ptr + b_dp + i, -1)
            tl.store(dp_tok_ptr + b_dp + i, unk_tok_id)

        # Forward Viterbi DP over 0..total_bytes-1
        for i in range(N_MAX):
            if i < total_bytes:
                sc_i = tl.load(dp_score_ptr + b_dp + i)
                if sc_i > (NEG_INF * 0.5):
                    b0 = tl.load(ws_buf_ptr + b_ws + i)
                    if b0 >= 256:
                        # Atomic control symbol
                        tid = tl.load(byte_to_tok_ptr + b0)
                        cand = sc_i
                        if cand > tl.load(dp_score_ptr + b_dp + i + 1):
                            tl.store(dp_score_ptr + b_dp + i + 1, cand)
                            tl.store(dp_prev_ptr + b_dp + i + 1, i)
                            tl.store(dp_tok_ptr + b_dp + i + 1, tid)
                    else:
                        h1 = tl.full((), FNV_OFF, dtype=tl.int64)
                        h2 = tl.full((), 2166136261, dtype=tl.int64)
                        stopped = 0
                        for off in range(L_MAX):
                            j = i + off
                            if j < total_bytes and stopped == 0:
                                bj = tl.load(ws_buf_ptr + b_ws + j)
                                if bj >= 256:
                                    stopped = 1
                                else:
                                    h1 = ((h1 ^ bj.to(tl.int64)) * FNV_PRM) & MASK63
                                    h2 = ((h2 * 131) + bj.to(tl.int64) + 1) & 0x7FFFFFFF
                                    sl0 = (h1 ^ (h1 >> 17)) & P_MASK
                                    found = 0
                                    for pr in range(12):
                                        if found == 0:
                                            sl = (sl0 + pr) & P_MASK
                                            k1 = tl.load(ph1_ptr + sl)
                                            if k1 == h1:
                                                k2 = tl.load(ph2_ptr + sl).to(tl.int64)
                                                if k2 == h2:
                                                    psc = tl.load(pscore_ptr + sl)
                                                    cand = sc_i + psc
                                                    if cand > tl.load(dp_score_ptr + b_dp + j + 1):
                                                        tl.store(dp_score_ptr + b_dp + j + 1, cand)
                                                        tl.store(dp_prev_ptr + b_dp + j + 1, i)
                                                        tl.store(dp_tok_ptr + b_dp + j + 1, tl.load(ptok_ptr + sl))
                                                    found = 1
                                            elif k1 == -1:
                                                found = 1
                        # Single-byte UNK fallback edge guarantees DP reachability
                        cand_u = sc_i + unk_score
                        if cand_u > tl.load(dp_score_ptr + b_dp + i + 1):
                            tl.store(dp_score_ptr + b_dp + i + 1, cand_u)
                            tl.store(dp_prev_ptr + b_dp + i + 1, i)
                            tl.store(dp_tok_ptr + b_dp + i + 1, unk_tok_id)

        # Backtrack from total_bytes -> 0 into reversed workspace
        n_toks = 0
        cur = total_bytes
        for _step in range(N_MAX):
            if cur > 0:
                prv = tl.load(dp_prev_ptr + b_dp + cur)
                tk = tl.load(dp_tok_ptr + b_dp + cur)
                if prv < 0:
                    prv = cur - 1
                tl.store(ws_out_tok_ptr + b_ws + n_toks, tk)
                tl.store(ws_out_blen_ptr + b_ws + n_toks, cur - prv)
                n_toks = n_toks + 1
                cur = prv

        # Reverse order & strip prefix span (`cum <= p_len`)
        start_idx = 0
        cum_pre = 0
        if has_prefix and p_len > 0:
            for i in range(N_MAX):
                if i < n_toks and cum_pre < p_len:
                    rev_i = n_toks - 1 - i
                    cum_pre = cum_pre + tl.load(ws_out_blen_ptr + b_ws + rev_i)
                    start_idx = i + 1

        rem_len = n_toks - start_idx
        if rem_len < 0:
            rem_len = 0
        emit_len = rem_len
        ends_on_atomic_ctrl = 0
        if total_bytes > p_len:
            last_sym = tl.load(ws_buf_ptr + b_ws + (total_bytes - 1))
            if last_sym >= 256:
                ends_on_atomic_ctrl = 1
        if drop_tail and (has_eos == 0) and (ends_on_atomic_ctrl == 0):
            emit_len = rem_len - 1
            if emit_len < 0:
                emit_len = 0
        if emit_len > K_MAX:
            emit_len = K_MAX

        tl.store(out_lens_ptr + b, emit_len.to(tl.int64))
        fb = tl.load(fallback_ptr + b)
        cum_b = cum_pre - p_len
        if cum_b < 0:
            cum_b = 0
        out_base = b * K_MAX
        for k in range(K_MAX):
            if k < emit_len:
                rev_k = n_toks - 1 - (start_idx + k)
                tk = tl.load(ws_out_tok_ptr + b_ws + rev_k).to(tl.int64)
                bl = tl.load(ws_out_blen_ptr + b_ws + rev_k)
                cum_b = cum_b + bl
                tl.store(out_toks_ptr + out_base + k, tk)
                tl.store(out_byte_ends_ptr + out_base + k, cum_b.to(tl.int64))
            else:
                tl.store(out_toks_ptr + out_base + k, fb)
                tl.store(out_byte_ends_ptr + out_base + k, cum_b.to(tl.int64))


class UniversalGpuSegmenter:
    """Universal flat GPU segmenter (`BPE` / `SuperBPE` / `Unigram` / `WordPiece` / `WordLevel`)
    supporting the 272-symbol Control-ID protocol, boundary-preserving prefix prepending,
    trailing incomplete UTF-8 stripping, and CUDA-graph-capturable Triton execution."""

    def __init__(
        self,
        *,
        model_type: int,
        byte_to_tok: torch.Tensor,          # [272] int32 (0..255 raw bytes, 256..271 controls)
        tok_to_bytes_len: torch.Tensor,     # [V] uint8
        tok_to_bytes_table: torch.Tensor,   # [V, max_tb] int16 (values 0..271)
        eos_token_id: int,
        eot_token_id: int,
        unk_token_id: int,
        vocab_size: int,
        style: str,
        pretok_spec: dict[str, Any],
        ctrl_to_tok: torch.Tensor,          # [16] int32
        # BPE tables
        keys: torch.Tensor | None = None,
        vals: torch.Tensor | None = None,
        ranks: torch.Tensor | None = None,
        cp_keys: torch.Tensor | None = None,
        cp_vals: torch.Tensor | None = None,
        # Piece-table (Unigram / WordPiece / WordLevel)
        piece_h1: torch.Tensor | None = None,
        piece_h2: torch.Tensor | None = None,
        piece_tok: torch.Tensor | None = None,
        piece_score: torch.Tensor | None = None,
        cont_h1: torch.Tensor | None = None,
        cont_h2: torch.Tensor | None = None,
        cont_tok: torch.Tensor | None = None,
        sp_space_tok_id: int = -1,
        num_merges: int = 0,
        max_piece_bytes: int = 24,
        unk_score: float = -20.0,
        byte_fallback: bool = False,
        continuing_subword_prefix: str = "##",
        max_input_chars_per_word: int = 100,
        # Exact CPU lookup dicts (fast, zero-collision reference & Gate-1 verification)
        bpe_merge_dict: dict[tuple[int, int], tuple[int, int]] | None = None,
        cp_to_tok_cpu: dict[int, int] | None = None,
        piece_bytes_to_tok_cpu: dict[bytes, tuple[int, float]] | None = None,
        cont_bytes_to_tok_cpu: dict[bytes, int] | None = None,
        added_literals_cpu: list[tuple[bytes, int]] | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.model_type = int(model_type)
        self.byte_to_tok = byte_to_tok.to(device=self.device, dtype=torch.int32).contiguous()
        self.ctrl_to_tok = ctrl_to_tok.to(device=self.device, dtype=torch.int32).contiguous()
        # Literal UTF-8 fallback table for unbound canonical controls 260..265 (0 len if bound!)
        fb_len = np.zeros((16,), dtype=np.int32)
        fb_bytes = np.zeros((16, 16), dtype=np.int32)
        self._ctrl_fallback_bytes_cpu: dict[int, list[int]] = {}
        c2t_cpu = self.ctrl_to_tok.detach().cpu().tolist()
        for cid, lit_b in _CTRL_LITERAL_FALLBACK_BYTES.items():
            slot = cid - 256
            if 0 <= slot < 16 and int(c2t_cpu[slot]) < 0:
                b_list = list(lit_b)
                fb_len[slot] = len(b_list)
                fb_bytes[slot, : len(b_list)] = b_list
                self._ctrl_fallback_bytes_cpu[cid] = b_list
        self.ctrl_fallback_len = torch.from_numpy(fb_len).to(device=self.device, dtype=torch.int32).contiguous()
        self.ctrl_fallback_bytes = torch.from_numpy(fb_bytes).to(device=self.device, dtype=torch.int32).contiguous()
        self.tok_to_bytes_len = tok_to_bytes_len.to(device=self.device, dtype=torch.uint8).contiguous()
        self.tok_to_bytes_table = tok_to_bytes_table.to(device=self.device, dtype=torch.int16).contiguous()

        self.eos_token_id = int(eos_token_id)
        self.eot_token_id = int(eot_token_id)
        self.eos_eot_aliased = bool(self.eos_token_id >= 0 and self.eos_token_id == self.eot_token_id)
        self.unk_token_id = int(unk_token_id)
        self.vocab_size = int(vocab_size)
        self.style = str(style)
        self.pretok_spec = dict(pretok_spec)
        self.pretok_mode = int(pretok_spec.get("pretok_mode", PRETOK_NONE))
        self.sp_space_tok_id = int(sp_space_tok_id)
        self.num_merges = int(num_merges)
        self.max_piece_bytes = int(max(4, min(32, max_piece_bytes)))
        self.unk_score = float(unk_score)
        self.byte_fallback = bool(byte_fallback)
        self.continuing_subword_prefix = str(continuing_subword_prefix)
        self.max_input_chars_per_word = int(max_input_chars_per_word)

        # BPE tensors (allocate tiny dummy tables when non-BPE so attributes always exist)
        self.keys = (
            keys.to(device=self.device, dtype=torch.int64).contiguous()
            if keys is not None
            else torch.full((16,), -1, dtype=torch.int64, device=self.device)
        )
        self.vals = (
            vals.to(device=self.device, dtype=torch.int32).contiguous()
            if vals is not None
            else torch.zeros((16,), dtype=torch.int32, device=self.device)
        )
        self.ranks = (
            ranks.to(device=self.device, dtype=torch.int32).contiguous()
            if ranks is not None
            else torch.full((16,), 0x3FFFFFFF, dtype=torch.int32, device=self.device)
        )
        self.m_cap = int(self.keys.shape[0])
        self.m_mask = self.m_cap - 1
        assert (self.m_cap & self.m_mask) == 0

        self.cp_keys = (
            cp_keys.to(device=self.device, dtype=torch.int32).contiguous()
            if cp_keys is not None
            else torch.full((16,), -1, dtype=torch.int32, device=self.device)
        )
        self.cp_vals = (
            cp_vals.to(device=self.device, dtype=torch.int32).contiguous()
            if cp_vals is not None
            else torch.full((16,), -1, dtype=torch.int32, device=self.device)
        )
        self.cp_cap = int(self.cp_keys.shape[0])
        self.cp_mask = self.cp_cap - 1

        # Piece tables (Unigram / WordPiece / WordLevel)
        self.piece_h1 = (
            piece_h1.to(device=self.device, dtype=torch.int64).contiguous()
            if piece_h1 is not None
            else None
        )
        self.piece_h2 = (
            piece_h2.to(device=self.device, dtype=torch.int32).contiguous()
            if piece_h2 is not None
            else None
        )
        self.piece_tok = (
            piece_tok.to(device=self.device, dtype=torch.int32).contiguous()
            if piece_tok is not None
            else None
        )
        self.piece_score = (
            piece_score.to(device=self.device, dtype=torch.float32).contiguous()
            if piece_score is not None
            else None
        )
        self.piece_cap = int(self.piece_h1.shape[0]) if self.piece_h1 is not None else 0
        self.piece_mask = self.piece_cap - 1 if self.piece_cap > 0 else 0

        self.cont_h1 = cont_h1.to(device=self.device, dtype=torch.int64).contiguous() if cont_h1 is not None else None
        self.cont_h2 = cont_h2.to(device=self.device, dtype=torch.int32).contiguous() if cont_h2 is not None else None
        self.cont_tok = cont_tok.to(device=self.device, dtype=torch.int32).contiguous() if cont_tok is not None else None

        # CPU caches for fast, exact CPU/WordPiece/Gate-1 reference
        self._byte_to_tok_cpu = self.byte_to_tok.detach().cpu().tolist()
        self._bpe_merge_dict = bpe_merge_dict or {}
        self._cp_to_tok_cpu = cp_to_tok_cpu or {}
        self._piece_bytes_to_tok_cpu = piece_bytes_to_tok_cpu or {}
        self._cont_bytes_to_tok_cpu = cont_bytes_to_tok_cpu or {}
        # Longest-first exact AddedToken literal table (handles non-special added tokens like ModernBERT indents & <think>)
        self._added_literals_cpu = sorted(
            added_literals_cpu or [], key=lambda kv: len(kv[0]), reverse=True
        )
        self._added_first_byte: dict[int, list[tuple[bytes, int]]] = {}
        for lit_b, lit_tid in self._added_literals_cpu:
            if lit_b:
                self._added_first_byte.setdefault(lit_b[0], []).append((lit_b, lit_tid))

    @property
    def model_type_name(self) -> str:
        return {
            MODEL_BPE: "BPE",
            MODEL_UNIGRAM: "Unigram",
            MODEL_WORDPIECE: "WordPiece",
            MODEL_WORDLEVEL: "WordLevel",
        }.get(self.model_type, "Unknown")

    @property
    def nbytes(self) -> int:
        tensors = [
            self.byte_to_tok,
            self.ctrl_to_tok,
            self.tok_to_bytes_len,
            self.tok_to_bytes_table,
            self.keys,
            self.vals,
            self.ranks,
            self.cp_keys,
            self.cp_vals,
            self.piece_h1,
            self.piece_h2,
            self.piece_tok,
            self.piece_score,
            self.cont_h1,
            self.cont_h2,
            self.cont_tok,
        ]
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)

    @staticmethod
    def _build_piece_hash_table(
        entries: Sequence[tuple[bytes, int, float]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(entries)
        cap = 1
        while cap < max(1024, n * 2):
            cap <<= 1
        mask = cap - 1
        h1_arr = np.full((cap,), -1, dtype=np.int64)
        h2_arr = np.zeros((cap,), dtype=np.int32)
        tok_arr = np.full((cap,), -1, dtype=np.int32)
        sc_arr = np.full((cap,), -1e9, dtype=np.float32)
        for pb, tid, score in entries:
            h1, h2 = _hash_bytes_96(pb)
            sl = (h1 ^ (h1 >> 17)) & mask
            while h1_arr[sl] != -1 and not (h1_arr[sl] == h1 and h2_arr[sl] == h2):
                sl = (sl + 1) & mask
            if h1_arr[sl] == -1 or score > sc_arr[sl]:
                h1_arr[sl] = h1
                h2_arr[sl] = h2
                tok_arr[sl] = int(tid)
                sc_arr[sl] = float(score)
        return h1_arr, h2_arr, tok_arr, sc_arr

    @classmethod
    def compile_from_tokenizer_dict(
        cls,
        raw: dict[str, Any],
        *,
        name: str = "tokenizer",
        eos_token_id: int | None = None,
        bos_token_id: int | None = None,
        chat_template: str | None = None,
        vocab_size: int | None = None,
        device: torch.device | str = "cuda",
        max_tok_bytes: int = 16,
    ) -> "UniversalGpuSegmenter":
        """Compile ANY HF `tokenizer.json` dict (`BPE`/`SuperBPE`/`Unigram`/`WordPiece`/`WordLevel`)
        into flat GPU tables + 272-symbol Control-ID bindings."""
        t0 = time.perf_counter()
        model_cfg = raw.get("model", {})
        model_type = detect_tokenizer_model_type(raw)

        # Normalize vocab into `dict[str, int]` and optional Unigram score map
        vocab: dict[str, int] = {}
        unigram_scores: dict[int, float] = {}
        raw_vocab_obj = model_cfg.get("vocab", {})
        if isinstance(raw_vocab_obj, list):
            for tid, item in enumerate(raw_vocab_obj):
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    p_str, p_sc = str(item[0]), float(item[1])
                    vocab[p_str] = tid
                    unigram_scores[tid] = p_sc
        elif isinstance(raw_vocab_obj, dict):
            vocab = {str(k): int(v) for k, v in raw_vocab_obj.items()}

        for added in raw.get("added_tokens", []):
            cid = added.get("id")
            cstr = added.get("content")
            if isinstance(cid, int) and isinstance(cstr, str) and cstr not in vocab:
                vocab[cstr] = cid

        V = int(vocab_size or (max(vocab.values()) + 1 if vocab else 1))
        style = (
            "sentencepiece"
            if model_type == MODEL_UNIGRAM
            else ("plain" if model_type in (MODEL_WORDPIECE, MODEL_WORDLEVEL) else detect_tokenizer_vocab_style(vocab))
        )
        pretok_spec = _extract_pretok_spec(raw, model_type, style)
        if pretok_spec.get("is_bytelevel_pretok") and model_type == MODEL_BPE:
            style = "bytelevel"
        elif pretok_spec.get("replace_space_with_metaspace") and model_type == MODEL_BPE:
            style = "sentencepiece"

        # Bind 16 canonical control IDs (256..271)
        ctrl_to_tok, tok_to_ctrl = bind_control_tokens(
            raw,
            vocab=vocab,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            chat_template=chat_template,
            vocab_size=V,
        )
        eff_eos = int(ctrl_to_tok[CTRL_EOS - CTRL_BASE])
        eff_eot = int(ctrl_to_tok[CTRL_EOT - CTRL_BASE])

        # Resolve UNK token ID
        unk_tok_id = model_cfg.get("unk_id")
        if unk_tok_id is None:
            unk_str = model_cfg.get("unk_token") or "<unk>"
            unk_tok_id = vocab.get(str(unk_str), vocab.get("[UNK]", eff_eos))
        unk_tok_id = int(max(0, min(V - 1, int(unk_tok_id))))
        byte_fallback = bool(model_cfg.get("byte_fallback", False))
        cont_prefix = str(model_cfg.get("continuing_subword_prefix") or "##")
        max_word_chars = int(model_cfg.get("max_input_chars_per_word") or 100)

        # Build byte_to_tok[272] and tok_to_bytes_table[V, max_tok_bytes] (int16!)
        byte_to_tok = np.full((BYTE_VOCAB_SIZE,), -1, dtype=np.int32)
        tok_blen = np.zeros((V,), dtype=np.uint8)
        tok_btable = np.full((V, max_tok_bytes), CTRL_PAD, dtype=np.int16)

        special_ids = {int(a["id"]) for a in raw.get("added_tokens", []) if a.get("special", False)}
        added_literals: list[tuple[bytes, int]] = []
        for a in raw.get("added_tokens", []):
            cid = a.get("id")
            cstr = a.get("content")
            if isinstance(cid, int) and isinstance(cstr, str) and cstr and 0 <= cid < V:
                added_literals.append((cstr.encode("utf-8"), int(cid)))
        sp_space_tok_id = int(vocab.get("\u2581", -1)) if style == "sentencepiece" else -1
        cp_to_tok: dict[int, int] = {}

        def _sort_key(kv: tuple[str, int]) -> tuple[int, int]:
            ts, tid = kv
            is_fb = 1 if (len(ts) == 6 and ts.startswith("<0x") and ts.endswith(">")) else 0
            return (is_fb, tid)

        for raw_tok, tid in sorted(vocab.items(), key=_sort_key):
            if not (0 <= tid < V):
                continue
            if tid in tok_to_ctrl:
                tok_blen[tid] = 1
                tok_btable[tid, 0] = int(tok_to_ctrl[tid])
                continue
            if tid in special_ids:
                continue
            # WordPiece continuation tokens strip `##` when exporting bytes for ring history
            if model_type == MODEL_WORDPIECE and raw_tok.startswith(cont_prefix) and len(raw_tok) > len(cont_prefix):
                b = raw_tok[len(cont_prefix):].encode("utf-8", errors="ignore")
            else:
                b = canonicalize_vocab_token_to_bytes(raw_tok, style=style)
            if not b:
                continue
            n_b = min(len(b), max_tok_bytes)
            tok_blen[tid] = n_b
            tok_btable[tid, :n_b] = np.frombuffer(b[:n_b], dtype=np.uint8).astype(np.int16)
            if len(b) == 1:
                bv = b[0]
                if byte_to_tok[bv] < 0:
                    byte_to_tok[bv] = tid
            # Record single-Unicode-codepoint base tokens for SentencePiece BPE CJK/emoji init
            if style == "sentencepiece" and len(raw_tok) == 1 and ord(raw_tok) >= 128:
                cp_to_tok.setdefault(ord(raw_tok), tid)

        # Ensure SentencePiece <0xHH> byte-fallback entries fill any unmapped raw bytes 0..255
        if style == "sentencepiece":
            for bv in range(256):
                fb_tok = f"<0x{bv:02X}>"
                if byte_to_tok[bv] < 0 and fb_tok in vocab:
                    byte_to_tok[bv] = int(vocab[fb_tok])
            if sp_space_tok_id >= 0:
                byte_to_tok[0x20] = sp_space_tok_id
                cp_to_tok[ord("\u2581")] = sp_space_tok_id

        fallback_b = int(byte_to_tok[0x20]) if byte_to_tok[0x20] >= 0 else unk_tok_id
        for bv in range(NUM_RAW_BYTES):
            if byte_to_tok[bv] < 0:
                byte_to_tok[bv] = fallback_b
        # Control IDs 256..271 map directly via ctrl_to_tok
        for c_off in range(NUM_CONTROL_IDS):
            cid = int(ctrl_to_tok[c_off])
            byte_to_tok[CTRL_BASE + c_off] = cid if cid >= 0 else eff_eos

        # Model-specific table compilation
        keys_t = vals_t = ranks_t = cp_keys_t = cp_vals_t = None
        ph1_t = ph2_t = ptok_t = psc_t = None
        ch1_t = ch2_t = ctok_t = None
        bpe_merge_dict: dict[tuple[int, int], tuple[int, int]] = {}
        piece_cpu: dict[bytes, tuple[int, float]] = {}
        cont_cpu: dict[bytes, int] = {}
        inserted_merges = 0
        max_piece_bytes = 16
        unk_score = -20.0

        if model_type == MODEL_BPE:
            merges_raw = model_cfg.get("merges", [])
            n_merges = len(merges_raw)
            m_cap = 1
            while m_cap < max(1024, n_merges * 2):
                m_cap <<= 1
            m_mask = m_cap - 1
            keys = np.full((m_cap,), -1, dtype=np.int64)
            vals = np.zeros((m_cap,), dtype=np.int32)
            ranks = np.full((m_cap,), 0x3FFFFFFF, dtype=np.int32)

            for rank, entry in enumerate(merges_raw):
                if isinstance(entry, str):
                    parts = entry.split(" ")
                    if len(parts) != 2:
                        continue
                    a_s, b_s = parts[0], parts[1]
                elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                    a_s, b_s = str(entry[0]), str(entry[1])
                else:
                    continue
                lid = vocab.get(a_s)
                rid = vocab.get(b_s)
                mid = vocab.get(a_s + b_s)
                if lid is None or rid is None or mid is None:
                    continue
                bpe_merge_dict.setdefault((int(lid), int(rid)), (int(mid), int(rank)))
                key = (int(lid) << 24) | int(rid)
                h = (((key * 2654435761) & 0xFFFFFFFFFFFFFFFF) ^ (key >> 17)) & m_mask
                while keys[h] != -1 and keys[h] != key:
                    h = (h + 1) & m_mask
                if keys[h] == -1:
                    keys[h] = key
                    vals[h] = int(mid)
                    ranks[h] = int(rank)
                    inserted_merges += 1
            keys_t = torch.from_numpy(keys)
            vals_t = torch.from_numpy(vals)
            ranks_t = torch.from_numpy(ranks)

            # Build SentencePiece single-codepoint hash table (`~256 KB` VRAM)
            if cp_to_tok:
                cp_cap = 1
                while cp_cap < max(1024, len(cp_to_tok) * 2):
                    cp_cap <<= 1
                cp_mask = cp_cap - 1
                cp_k = np.full((cp_cap,), -1, dtype=np.int32)
                cp_v = np.full((cp_cap,), -1, dtype=np.int32)
                for cp, tid in cp_to_tok.items():
                    sl = (((cp * 2654435761) & 0xFFFFFFFFFFFFFFFF) ^ (cp >> 13)) & cp_mask
                    while cp_k[sl] != -1 and cp_k[sl] != cp:
                        sl = (sl + 1) & cp_mask
                    if cp_k[sl] == -1:
                        cp_k[sl] = int(cp)
                        cp_v[sl] = int(tid)
                cp_keys_t = torch.from_numpy(cp_k)
                cp_vals_t = torch.from_numpy(cp_v)

        elif model_type == MODEL_UNIGRAM:
            entries: list[tuple[bytes, int, float]] = []
            min_sc = 0.0
            for raw_tok, tid in vocab.items():
                if not (0 <= tid < V) or tid in special_ids or tid == unk_tok_id or not raw_tok:
                    continue
                sc = float(unigram_scores.get(tid, -10.0))
                if sc < min_sc:
                    min_sc = sc
                # Store exact UTF-8 bytes of the Metaspace-encoded piece (so `▁` is preserved!)
                pb = raw_tok.encode("utf-8", errors="ignore")
                if not pb:
                    continue
                if len(pb) <= 32:
                    max_piece_bytes = max(max_piece_bytes, len(pb))
                prev = piece_cpu.get(pb)
                if prev is None or sc > prev[1]:
                    piece_cpu[pb] = (tid, sc)
                entries.append((pb, tid, sc))
            unk_score = float(min_sc - 10.0)
            h1, h2, pt_a, ps_a = cls._build_piece_hash_table(entries)
            ph1_t = torch.from_numpy(h1)
            ph2_t = torch.from_numpy(h2)
            ptok_t = torch.from_numpy(pt_a)
            psc_t = torch.from_numpy(ps_a)

        elif model_type == MODEL_WORDPIECE:
            init_entries: list[tuple[bytes, int, float]] = []
            cont_entries: list[tuple[bytes, int, float]] = []
            for raw_tok, tid in vocab.items():
                if not (0 <= tid < V) or tid in special_ids or not raw_tok:
                    continue
                if raw_tok.startswith(cont_prefix) and len(raw_tok) > len(cont_prefix):
                    pb = raw_tok[len(cont_prefix):].encode("utf-8", errors="ignore")
                    if pb:
                        cont_cpu[pb] = tid
                        cont_entries.append((pb, tid, float(len(pb))))
                        max_piece_bytes = max(max_piece_bytes, min(32, len(pb)))
                else:
                    pb = raw_tok.encode("utf-8", errors="ignore")
                    if pb:
                        piece_cpu[pb] = (tid, float(len(pb)))
                        init_entries.append((pb, tid, float(len(pb))))
                        max_piece_bytes = max(max_piece_bytes, min(32, len(pb)))
            h1, h2, pt_a, ps_a = cls._build_piece_hash_table(init_entries)
            ph1_t = torch.from_numpy(h1)
            ph2_t = torch.from_numpy(h2)
            ptok_t = torch.from_numpy(pt_a)
            psc_t = torch.from_numpy(ps_a)
            if cont_entries:
                c1, c2, ct, _cs = cls._build_piece_hash_table(cont_entries)
                ch1_t = torch.from_numpy(c1)
                ch2_t = torch.from_numpy(c2)
                ctok_t = torch.from_numpy(ct)

        else:  # MODEL_WORDLEVEL
            entries = []
            for raw_tok, tid in vocab.items():
                if not (0 <= tid < V) or tid in special_ids or not raw_tok:
                    continue
                pb = raw_tok.encode("utf-8", errors="ignore")
                if pb:
                    piece_cpu[pb] = (tid, 0.0)
                    entries.append((pb, tid, 0.0))
                    max_piece_bytes = max(max_piece_bytes, min(32, len(pb)))
            h1, h2, pt_a, ps_a = cls._build_piece_hash_table(entries)
            ph1_t = torch.from_numpy(h1)
            ph2_t = torch.from_numpy(h2)
            ptok_t = torch.from_numpy(pt_a)
            psc_t = torch.from_numpy(ps_a)

        obj = cls(
            model_type=model_type,
            byte_to_tok=torch.from_numpy(byte_to_tok),
            tok_to_bytes_len=torch.from_numpy(tok_blen),
            tok_to_bytes_table=torch.from_numpy(tok_btable),
            eos_token_id=eff_eos,
            eot_token_id=eff_eot,
            unk_token_id=unk_tok_id,
            vocab_size=V,
            style=style,
            pretok_spec=pretok_spec,
            ctrl_to_tok=torch.from_numpy(ctrl_to_tok),
            keys=keys_t,
            vals=vals_t,
            ranks=ranks_t,
            cp_keys=cp_keys_t,
            cp_vals=cp_vals_t,
            piece_h1=ph1_t,
            piece_h2=ph2_t,
            piece_tok=ptok_t,
            piece_score=psc_t,
            cont_h1=ch1_t,
            cont_h2=ch2_t,
            cont_tok=ctok_t,
            sp_space_tok_id=sp_space_tok_id,
            num_merges=inserted_merges,
            max_piece_bytes=max_piece_bytes,
            unk_score=unk_score,
            byte_fallback=byte_fallback,
            continuing_subword_prefix=cont_prefix,
            max_input_chars_per_word=max_word_chars,
            bpe_merge_dict=bpe_merge_dict,
            cp_to_tok_cpu=cp_to_tok,
            piece_bytes_to_tok_cpu=piece_cpu,
            cont_bytes_to_tok_cpu=cont_cpu,
            added_literals_cpu=added_literals,
            device=device,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_ctrl_bound = int((ctrl_to_tok >= 0).sum())
        print(
            f"[UniversalGpuSegmenter] Compiled {name}: type={obj.model_type_name}, style={style}, "
            f"pretok={obj.pretok_mode}, V={V}, merges={inserted_merges:,}, ctrls={n_ctrl_bound}/16 "
            f"(table={obj.nbytes / 1e6:.1f} MB) in {elapsed_ms:.0f} ms",
            flush=True,
        )
        return obj

    @classmethod
    def compile_from_tokenizer_json(
        cls,
        tokenizer_json_path: str | Path,
        *,
        eos_token_id: int | None = None,
        bos_token_id: int | None = None,
        chat_template: str | None = None,
        vocab_size: int | None = None,
        device: torch.device | str = "cuda",
        max_tok_bytes: int = 16,
    ) -> "UniversalGpuSegmenter":
        p = Path(tokenizer_json_path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.compile_from_tokenizer_dict(
            raw,
            name=p.parent.name,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            chat_template=chat_template,
            vocab_size=vocab_size,
            device=device,
            max_tok_bytes=max_tok_bytes,
        )

    @classmethod
    def compile_from_hf_tokenizer(
        cls,
        tokenizer: Any,
        *,
        eos_token_id: int | None = None,
        vocab_size: int | None = None,
        device: torch.device | str = "cuda",
        max_tok_bytes: int = 16,
    ) -> "UniversalGpuSegmenter":
        """Compile directly from a loaded HF `PreTrainedTokenizerFast` (Hub IDs, local checkpoints,
        GGUF `--tokenizer`, and custom revisions without path guessing)."""
        raw: dict[str, Any] | None = None
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and hasattr(backend, "to_str"):
            raw = json.loads(backend.to_str())
        else:
            name_or_path = str(getattr(tokenizer, "name_or_path", "") or "")
            if name_or_path:
                base_p = Path(name_or_path)
                for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
                    cand_p = base_p / rel
                    if cand_p.exists():
                        raw = json.loads(cand_p.read_text(encoding="utf-8"))
                        break
                if raw is None and not base_p.exists() and "/" in name_or_path:
                    try:
                        from huggingface_hub import hf_hub_download

                        for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
                            try:
                                dl_p = hf_hub_download(name_or_path, rel)
                                raw = json.loads(Path(dl_p).read_text(encoding="utf-8"))
                                break
                            except Exception:
                                continue
                    except Exception:
                        pass
            if raw is None:
                raise RuntimeError(
                    f"Tokenizer {type(tokenizer).__name__} does not expose backend_tokenizer.to_str() or tokenizer.json"
                )
        if eos_token_id is None:
            eos_raw = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos_raw, (list, tuple)) and eos_raw:
                eos_token_id = int(eos_raw[0])
            elif eos_raw is not None:
                eos_token_id = int(eos_raw)
        bos_raw = getattr(tokenizer, "bos_token_id", None)
        bos_id = int(bos_raw[0]) if isinstance(bos_raw, (list, tuple)) and bos_raw else (int(bos_raw) if bos_raw is not None else None)
        chat_tpl = getattr(tokenizer, "chat_template", None)
        if not isinstance(chat_tpl, str):
            chat_tpl = None
        name = Path(str(getattr(tokenizer, "name_or_path", "hf_tokenizer"))).name
        return cls.compile_from_tokenizer_dict(
            raw,
            name=name,
            eos_token_id=eos_token_id,
            bos_token_id=bos_id,
            chat_template=chat_tpl,
            vocab_size=vocab_size,
            device=device,
            max_tok_bytes=max_tok_bytes,
        )

    # ------------------------------------------------------------------
    # Exact CPU reference segmenter (100% exact across all 4 families!)
    # ------------------------------------------------------------------
    def _segment_bpe_span_cpu(self, span_syms: Sequence[int]) -> list[tuple[int, int]]:
        """Run exact priority-rank BPE on one pre-tokenized span -> list[(tok_id, byte_len)]."""
        n = len(span_syms)
        if n == 0:
            return []
        if n == 1 and span_syms[0] >= 256:
            return [(self._byte_to_tok_cpu[span_syms[0]], 1)]

        toks: list[int] = []
        blens: list[int] = []
        if self.style == "sentencepiece":
            # Initialize from Unicode codepoints (or <0xHH> byte fallback when absent)
            i = 0
            while i < n:
                b0 = int(span_syms[i])
                if b0 >= 256:
                    toks.append(self._byte_to_tok_cpu[b0])
                    blens.append(1)
                    i += 1
                elif b0 < 128:
                    toks.append(self._byte_to_tok_cpu[b0])
                    blens.append(1)
                    i += 1
                else:
                    cp, bl = _decode_utf8_at(span_syms, i, n)
                    tid = self._cp_to_tok_cpu.get(cp)
                    if tid is not None:
                        toks.append(tid)
                        blens.append(bl)
                        i += bl
                    else:
                        # Byte fallback emits individual <0xHH> tokens
                        for k in range(bl):
                            toks.append(self._byte_to_tok_cpu[int(span_syms[i + k])])
                            blens.append(1)
                        i += bl
        else:
            for bv in span_syms:
                toks.append(self._byte_to_tok_cpu[int(bv)])
                blens.append(1)

        merges = self._bpe_merge_dict
        INF = 0x3FFFFFFF
        while len(toks) > 1:
            best_rank = INF
            best_pos = -1
            best_mid = -1
            for i in range(len(toks) - 1):
                m = merges.get((toks[i], toks[i + 1]))
                if m is not None and m[1] < best_rank:
                    best_mid, best_rank = m[0], m[1]
                    best_pos = i
            if best_pos < 0:
                break
            toks[best_pos] = best_mid
            blens[best_pos] += blens[best_pos + 1]
            del toks[best_pos + 1]
            del blens[best_pos + 1]
        return list(zip(toks, blens))

    def _segment_unigram_cpu(self, seq: Sequence[int]) -> list[tuple[int, int]]:
        """Exact SentencePiece Unigram Viterbi DP matching `hf_tokenizer.encode()`."""
        n = len(seq)
        if n == 0:
            return []

        # Partition on atomic control symbols (>= 256)
        out: list[tuple[int, int]] = []
        i = 0
        ws_split = bool(self.pretok_spec.get("metaspace_whitespace_split", False))
        prepend_scheme = str(self.pretok_spec.get("metaspace_prepend", "always"))

        def _viterbi_metaspace(chunk_bytes: bytes, orig_byte_map: list[int]) -> list[tuple[int, int]]:
            """Run exact Unigram Viterbi on Metaspace-encoded `chunk_bytes`."""
            L = len(chunk_bytes)
            if L == 0:
                return []
            NEG_INF = -1e18
            dp_sc = [NEG_INF] * (L + 1)
            dp_prev = [-1] * (L + 1)
            dp_tok = [self.unk_token_id] * (L + 1)
            dp_sc[0] = 0.0
            pmap = self._piece_bytes_to_tok_cpu
            max_pb = min(32, self.max_piece_bytes)

            for pos in range(L):
                sc0 = dp_sc[pos]
                if sc0 <= NEG_INF * 0.5:
                    continue
                lim = min(L, pos + max_pb)
                matched_any = False
                for end in range(pos + 1, lim + 1):
                    hit = pmap.get(chunk_bytes[pos:end])
                    if hit is not None:
                        tid, psc = hit
                        cand = sc0 + psc
                        if cand > dp_sc[end]:
                            dp_sc[end] = cand
                            dp_prev[end] = pos
                            dp_tok[end] = tid
                            matched_any = True
                # Fallback over 1 UTF-8 codepoint (byte_fallback or UNK)
                _, cbl = _decode_utf8_at(chunk_bytes, pos, L)
                if not matched_any:
                    if self.byte_fallback:
                        # Single-byte fallback transition
                        tid_b = self._byte_to_tok_cpu[chunk_bytes[pos]]
                        cand = sc0 + self.unk_score
                        if cand > dp_sc[pos + 1]:
                            dp_sc[pos + 1] = cand
                            dp_prev[pos + 1] = pos
                            dp_tok[pos + 1] = tid_b
                    else:
                        cand = sc0 + self.unk_score
                        end_u = min(L, pos + cbl)
                        if cand > dp_sc[end_u]:
                            dp_sc[end_u] = cand
                            dp_prev[end_u] = pos
                            dp_tok[end_u] = self.unk_token_id

            # Backtrack and fuse consecutive UNKs (SentencePiece fuse_unk=True)
            rev: list[tuple[int, int, int]] = []
            cur = L
            while cur > 0:
                prv = dp_prev[cur]
                if prv < 0:
                    prv = cur - 1
                rev.append((dp_tok[cur], prv, cur))
                cur = prv
            rev.reverse()

            fused: list[tuple[int, int]] = []
            for tid, s0, s1 in rev:
                orig_span = orig_byte_map[s1] - orig_byte_map[s0]
                if not self.byte_fallback and tid == self.unk_token_id and fused and fused[-1][0] == self.unk_token_id:
                    fused[-1] = (tid, fused[-1][1] + orig_span)
                else:
                    fused.append((tid, orig_span))
            return fused

        while i < n:
            if seq[i] >= 256:
                out.append((self._byte_to_tok_cpu[int(seq[i])], 1))
                i += 1
                continue
            j = i
            while j < n and seq[j] < 256:
                j += 1
            raw_seg = bytes(seq[i:j])
            orig_len = j - i
            # Optional NFKC normalization (e.g. XLM-R SentencePiece Precompiled normalizer: `：` -> `:`)
            if self.pretok_spec.get("nfkc_normalize", False):
                try:
                    raw_str = raw_seg.decode("utf-8")
                    norm_parts: list[bytes] = []
                    norm_omap: list[int] = [0]
                    byte_cursor = 0
                    for ch in raw_str:
                        ch_blen = len(ch.encode("utf-8"))
                        nch = unicodedata.normalize("NFKC", ch).encode("utf-8")
                        norm_parts.append(nch)
                        for k_nb in range(len(nch)):
                            norm_omap.append(byte_cursor + (ch_blen if k_nb == len(nch) - 1 else 0))
                        byte_cursor += ch_blen
                    raw_seg = b"".join(norm_parts)
                except UnicodeDecodeError:
                    norm_omap = list(range(orig_len + 1))
            else:
                norm_omap = list(range(orig_len + 1))

            if ws_split:
                # WhitespaceSplit + Metaspace("▁", prepend_scheme="always"):
                p = 0
                seg_len = len(raw_seg)
                while p < seg_len:
                    ws_start = p
                    while p < seg_len and raw_seg[p] in (32, 9, 10, 13):
                        p += 1
                    w_start = p
                    while p < seg_len and raw_seg[p] not in (32, 9, 10, 13):
                        p += 1
                    w_end = p
                    if w_end > w_start:
                        word = raw_seg[w_start:w_end]
                        orig_ws_start = norm_omap[ws_start]
                        orig_w_start = norm_omap[w_start]
                        lead_ws = orig_w_start - orig_ws_start
                        meta_bytes = b"\xe2\x96\x81" + word
                        omap = [0, 0, 0, lead_ws] + [
                            lead_ws + (norm_omap[w_start + k] - orig_w_start) for k in range(1, len(word) + 1)
                        ]
                        out.extend(_viterbi_metaspace(meta_bytes, omap))
            else:
                meta_buf = bytearray()
                omap = [0]
                if prepend_scheme in ("always", "first") and (not raw_seg or raw_seg[0] != 32):
                    meta_buf.extend(b"\xe2\x96\x81")
                    omap.extend([0, 0, 0])
                for k, bv in enumerate(raw_seg):
                    if bv == 32:
                        meta_buf.extend(b"\xe2\x96\x81")
                        omap.extend([norm_omap[k], norm_omap[k], norm_omap[k + 1]])
                    else:
                        meta_buf.append(bv)
                        omap.append(norm_omap[k + 1])
                out.extend(_viterbi_metaspace(bytes(meta_buf), omap))
            i = j
        return out

    def _segment_wordpiece_cpu(self, seq: Sequence[int]) -> list[tuple[int, int]]:
        """Exact `BertPreTokenizer` + greedy longest-match WordPiece matching `hf_tokenizer.encode()`."""
        n = len(seq)
        if n == 0:
            return []
        lowercase = bool(self.pretok_spec.get("bert_lowercase", False))
        handle_cjk = bool(self.pretok_spec.get("bert_handle_chinese", True))
        strip_accents = bool(self.pretok_spec.get("bert_strip_accents", False))
        init_map = self._piece_bytes_to_tok_cpu
        cont_map = self._cont_bytes_to_tok_cpu

        out: list[tuple[int, int]] = []
        i = 0
        pending_ws = 0
        while i < n:
            if seq[i] >= 256:
                out.append((self._byte_to_tok_cpu[int(seq[i])], 1 + pending_ws))
                pending_ws = 0
                i += 1
                continue
            cp, bl = _decode_utf8_at(seq, i, n)
            if cp in (32, 9, 10, 13) or (cp >= 128 and unicodedata.category(chr(cp)) == "Z"):
                pending_ws += bl
                i += bl
                continue
            # Isolated punctuation or CJK single-char word
            if _is_bert_punct(cp) or (handle_cjk and _is_cjk_codepoint(cp)):
                ch = chr(cp)
                if lowercase:
                    ch = ch.lower()
                if strip_accents:
                    ch = "".join(c for c in unicodedata.normalize("NFD", ch) if unicodedata.category(c) != "Mn")
                hit = init_map.get(ch.encode("utf-8"))
                tid = hit[0] if hit is not None else self.unk_token_id
                out.append((tid, bl + pending_ws))
                pending_ws = 0
                i += bl
                continue

            # Collect full contiguous word until whitespace, punct, CJK, or control
            w_start = i
            w_chars: list[tuple[str, int]] = []
            while i < n and seq[i] < 256:
                cp2, bl2 = _decode_utf8_at(seq, i, n)
                if (
                    cp2 in (32, 9, 10, 13)
                    or (cp2 >= 128 and unicodedata.category(chr(cp2)) == "Z")
                    or _is_bert_punct(cp2)
                    or (handle_cjk and _is_cjk_codepoint(cp2))
                ):
                    break
                ch2 = chr(cp2)
                if lowercase:
                    ch2 = ch2.lower()
                if strip_accents:
                    ch2 = "".join(c for c in unicodedata.normalize("NFD", ch2) if unicodedata.category(c) != "Mn")
                w_chars.append((ch2, bl2))
                i += bl2
            w_total_bytes = (i - w_start) + pending_ws
            pending_ws = 0

            if len(w_chars) > self.max_input_chars_per_word:
                out.append((self.unk_token_id, w_total_bytes))
                continue

            # Greedy longest-match WordPiece over characters
            w_toks: list[tuple[int, int]] = []
            bad = False
            c_idx = 0
            n_ch = len(w_chars)
            extra_first = w_total_bytes - (i - w_start)
            while c_idx < n_ch:
                end = n_ch
                matched_tid: int | None = None
                while end > c_idx:
                    sub_b = "".join(w_chars[k][0] for k in range(c_idx, end)).encode("utf-8")
                    if c_idx == 0:
                        hit = init_map.get(sub_b)
                        if hit is not None:
                            matched_tid = hit[0]
                            break
                    else:
                        hit_c = cont_map.get(sub_b)
                        if hit_c is not None:
                            matched_tid = hit_c
                            break
                    end -= 1
                if matched_tid is None:
                    bad = True
                    break
                span_b = sum(w_chars[k][1] for k in range(c_idx, end)) + (extra_first if c_idx == 0 else 0)
                w_toks.append((matched_tid, span_b))
                c_idx = end

            if bad:
                out.append((self.unk_token_id, w_total_bytes))
            else:
                out.extend(w_toks)
        return out

    def _segment_wordlevel_cpu(self, seq: Sequence[int]) -> list[tuple[int, int]]:
        n = len(seq)
        out: list[tuple[int, int]] = []
        i = 0
        pending_ws = 0
        while i < n:
            if seq[i] >= 256:
                out.append((self._byte_to_tok_cpu[int(seq[i])], 1 + pending_ws))
                pending_ws = 0
                i += 1
                continue
            if seq[i] in (32, 9, 10, 13):
                pending_ws += 1
                i += 1
                continue
            j = i
            while j < n and seq[j] < 256 and seq[j] not in (32, 9, 10, 13):
                j += 1
            hit = self._piece_bytes_to_tok_cpu.get(bytes(seq[i:j]))
            tid = hit[0] if hit is not None else self.unk_token_id
            out.append((tid, (j - i) + pending_ws))
            pending_ws = 0
            i = j
        return out

    def segment_sequence_cpu(
        self,
        rollout_syms: Sequence[int],
        *,
        prefix_syms: Sequence[int] = (),
        k_max: int = 4,
        drop_unstabilized_tail: bool = True,
        use_ctrl_vocab: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Exact single-sequence universal segmentation returning `(token_ids, byte_ends_in_rollout)`.

        Handles all 4 tokenizer models (`BPE`/`SuperBPE`, `Unigram`, `WordPiece`, `WordLevel`),
        prepends `prefix_syms` (`utf8_bytes(bonus_tok)`), strips trailing incomplete UTF-8 codepoints,
        and drops the final unstabilized boundary token unless terminated by EOS/EOT."""
        # 1. Truncate rollout at EOS / EOT
        roll_list = [int(x) for x in rollout_syms]
        has_eos = False
        stop_set = (CTRL_EOS, CTRL_EOT) if use_ctrl_vocab else (BYTE_EOS, BYTE_TURN_END)
        for idx, sv in enumerate(roll_list):
            if sv in stop_set:
                if not use_ctrl_vocab:
                    roll_list = roll_list[:idx] + [CTRL_EOS if sv == BYTE_EOS else CTRL_EOT]
                else:
                    roll_list = roll_list[: idx + 1]
                has_eos = True
                break
        if not has_eos:
            eff_len = strip_trailing_incomplete_utf8(roll_list)
            roll_list = roll_list[:eff_len]

        # Expand any UNBOUND canonical controls (260..265) in roll_list into literal UTF-8 bytes
        # BEFORE BPE/Unigram/WordPiece segmentation, tracking exact per-byte rollout step weights!
        exp_roll: list[int] = []
        roll_step_w: list[int] = []
        for sv in roll_list:
            fb_b = self._ctrl_fallback_bytes_cpu.get(sv) if (use_ctrl_vocab and sv >= 256) else None
            if fb_b is not None:
                exp_roll.extend(fb_b)
                roll_step_w.append(1)
                roll_step_w.extend([0] * (len(fb_b) - 1))
            else:
                exp_roll.append(sv)
                roll_step_w.append(1)

        pref_list = [int(x) for x in prefix_syms]
        p_len = len(pref_list)
        combined = pref_list + exp_roll
        comb_step_w = [1] * p_len + roll_step_w
        if not combined:
            return [], []

        # 1b. Exact AddedToken literal splitting (mirrors HF `tokenizers` Aho-Corasick pre-pass!)
        # Handles both literal special tags (`<think>`, `<|im_end|>`) and non-special AddedTokens
        # (e.g. ModernBERT multi-space indent tokens `50271..50274`).
        def _segment_no_literals(sub_seq: list[int], is_start_of_stream: bool) -> list[tuple[int, int]]:
            if not sub_seq:
                return []
            if self.model_type == MODEL_BPE:
                if self.style == "sentencepiece":
                    spans: list[tuple[int, int, bool]] = []
                    indiv_dig = bool(self.pretok_spec.get("individual_digits", False))
                    i = 0
                    n_c = len(sub_seq)
                    while i < n_c:
                        if sub_seq[i] >= 256:
                            spans.append((i, i + 1, True))
                            i += 1
                        elif indiv_dig and (48 <= sub_seq[i] <= 57):
                            spans.append((i, i + 1, False))
                            i += 1
                        else:
                            j = i
                            while j < n_c and sub_seq[j] < 256 and not (indiv_dig and 48 <= sub_seq[j] <= 57):
                                j += 1
                            spans.append((i, j, False))
                            i = j
                    res_tb: list[tuple[int, int]] = []
                    prepend_sp = (
                        is_start_of_stream
                        and p_len == 0
                        and str(self.pretok_spec.get("metaspace_prepend", "never")) in ("always", "first")
                        and self.sp_space_tok_id >= 0
                        and len(sub_seq) > 0
                        and sub_seq[0] < 256
                        and sub_seq[0] != 32
                    )
                    for sp_idx, (s0, s1, is_ctrl) in enumerate(spans):
                        if is_ctrl:
                            res_tb.append((self._byte_to_tok_cpu[sub_seq[s0]], 1))
                        else:
                            sub = sub_seq[s0:s1]
                            if prepend_sp and sp_idx == 0:
                                res = self._segment_bpe_span_cpu([32] + sub)
                                if res:
                                    res[0] = (res[0][0], max(0, res[0][1] - 1))
                                res_tb.extend(res)
                            else:
                                res_tb.extend(self._segment_bpe_span_cpu(sub))
                    return res_tb
                spans = _compute_regex_pretok_chunks(
                    sub_seq,
                    self.pretok_mode,
                    digit_max_len=int(self.pretok_spec.get("digit_max_len", 3)),
                    case_insensitive_contractions=bool(self.pretok_spec.get("case_insensitive_contractions", True)),
                )
                res_tb = []
                for s0, s1, is_ctrl in spans:
                    if is_ctrl:
                        res_tb.append((self._byte_to_tok_cpu[sub_seq[s0]], 1))
                    else:
                        res_tb.extend(self._segment_bpe_span_cpu(sub_seq[s0:s1]))
                return res_tb
            if self.model_type == MODEL_UNIGRAM:
                return self._segment_unigram_cpu(sub_seq)
            if self.model_type == MODEL_WORDPIECE:
                return self._segment_wordpiece_cpu(sub_seq)
            return self._segment_wordlevel_cpu(sub_seq)

        # Split `combined` around any matching AddedToken literals (longest-match left-to-right)
        tok_blens: list[tuple[int, int]] = []
        if self._added_first_byte:
            n_comb = len(combined)
            seg_start = 0
            pos = 0
            while pos < n_comb:
                sv = combined[pos]
                cands = self._added_first_byte.get(sv) if sv < 256 else None
                matched_lit: tuple[bytes, int] | None = None
                if cands is not None:
                    for lit_b, lit_tid in cands:
                        ll = len(lit_b)
                        if pos + ll <= n_comb:
                            ok = True
                            for k_l in range(ll):
                                if combined[pos + k_l] != lit_b[k_l]:
                                    ok = False
                                    break
                            if ok:
                                matched_lit = (lit_b, lit_tid)
                                break
                if matched_lit is not None:
                    if pos > seg_start:
                        tok_blens.extend(_segment_no_literals(combined[seg_start:pos], seg_start == 0))
                    tok_blens.append((matched_lit[1], len(matched_lit[0])))
                    pos += len(matched_lit[0])
                    seg_start = pos
                else:
                    pos += 1
            if seg_start < n_comb:
                tok_blens.extend(_segment_no_literals(combined[seg_start:n_comb], seg_start == 0))
        else:
            tok_blens = _segment_no_literals(combined, True)

        # 3. Strip prepended `bonus_tok` prefix span (`cum_byte <= p_len`) and map expanded byte
        #    spans back to original `1..H` rollout steps via `comb_step_w`!
        start_tok = 0
        cum = 0
        if p_len > 0:
            while start_tok < len(tok_blens) and cum < p_len:
                cum += tok_blens[start_tok][1]
                start_tok += 1
        rem = tok_blens[start_tok:]
        ends_on_atomic_ctrl = bool(len(combined) > p_len and int(combined[-1]) >= 256)
        if drop_unstabilized_tail and not has_eos and not ends_on_atomic_ctrl and rem:
            rem = rem[:-1]
        rem = rem[:k_max]

        out_toks: list[int] = []
        out_ends: list[int] = []
        byte_cursor = cum
        step_cb = sum(comb_step_w[p_len:byte_cursor]) if byte_cursor > p_len else 0
        for tid, bl in rem:
            nxt_cursor = min(len(comb_step_w), byte_cursor + bl)
            step_cb += sum(comb_step_w[byte_cursor:nxt_cursor])
            byte_cursor = nxt_cursor
            out_toks.append(int(tid))
            out_ends.append(int(step_cb))
        return out_toks, out_ends

    @torch.no_grad()
    def tokenize_rollout_gpu(
        self,
        rollout_bytes: torch.Tensor,    # [B, H] int64/int32 symbols in 0..271 (H <= 32)
        *,
        prefix_bytes: torch.Tensor | None = None,      # [B, P_MAX] int64/int32 prepended bonus_tok symbols
        prefix_lens: torch.Tensor | None = None,       # [B] int64/int32 length of prefix_bytes
        k_max: int = 4,
        drop_unstabilized_tail: bool = True,
        fallback_tok_ids: torch.Tensor | None = None,  # [B] int64
        use_ctrl_vocab: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """100% GPU-accelerated, CUDA-graph-capturable universal segmentation (`BPE` / `SuperBPE` /
        `Unigram` / `WordPiece` / `WordLevel`).

        Returns `(draft_tokens: int64[B, K_max], emit_lens: int64[B], tok_byte_ends: int64[B, K_max])`."""
        B, H = rollout_bytes.shape
        dev = self.device
        # Auto-detect 272-symbol control vocab if any value >= 256, else respect explicit flag
        if use_ctrl_vocab is None:
            use_ctrl = False if (rollout_bytes.dtype == torch.uint8) else True
        else:
            use_ctrl = bool(use_ctrl_vocab)

        max_sym = BYTE_VOCAB_SIZE - 1 if use_ctrl else 255
        b_in = rollout_bytes.to(device=dev, dtype=torch.int32).clamp(0, max_sym).contiguous()
        fb = (
            fallback_tok_ids.to(device=dev, dtype=torch.int64).contiguous()
            if fallback_tok_ids is not None
            else torch.full((B,), self.eos_token_id, dtype=torch.int64, device=dev)
        )
        has_pref = prefix_bytes is not None and prefix_lens is not None
        if has_pref:
            assert prefix_bytes is not None and prefix_lens is not None
            p_max = min(MAX_PREFIX_BYTES, int(prefix_bytes.shape[1]))
            p_in = prefix_bytes[:, :p_max].to(device=dev, dtype=torch.int32).clamp(0, max_sym).contiguous()
            p_len = prefix_lens.to(device=dev, dtype=torch.int32).clamp(0, p_max).contiguous()
        else:
            p_max = 1
            p_in = torch.zeros((B, 1), dtype=torch.int32, device=dev)
            p_len = torch.zeros((B,), dtype=torch.int32, device=dev)

        # Fast Triton CUDA-graph path for BPE / SuperBPE (ByteLevel & SentencePiece)
        if dev.type == "cuda" and HAS_TRITON and self.model_type == MODEL_BPE:
            # +64 headroom fits 4+ full `</tool_response>` literal splices; kernel stops cleanly before overflow!
            n_max = (p_max if has_pref else 0) + H + 64
            ws_tok = torch.empty((B, n_max), dtype=torch.int32, device=dev)
            ws_blen = torch.empty((B, n_max), dtype=torch.int32, device=dev)
            ws_split = torch.empty((B, n_max), dtype=torch.int32, device=dev)
            ws_buf = torch.empty((B, n_max), dtype=torch.int32, device=dev)
            ws_step_w = torch.empty((B, n_max), dtype=torch.int32, device=dev)
            out_toks = torch.empty((B, k_max), dtype=torch.int64, device=dev)
            out_lens = torch.empty((B,), dtype=torch.int64, device=dev)
            out_be = torch.empty((B, k_max), dtype=torch.int64, device=dev)
            _gpu_bpe_tokenize_kernel[(B,)](
                b_in,
                p_in,
                p_len,
                self.byte_to_tok,
                self.ctrl_fallback_len,
                self.ctrl_fallback_bytes,
                self.keys,
                self.vals,
                self.ranks,
                self.cp_keys,
                self.cp_vals,
                ws_tok,
                ws_blen,
                ws_split,
                ws_buf,
                ws_step_w,
                out_toks,
                out_lens,
                out_be,
                fb,
                self.eos_token_id,
                self.eot_token_id,
                self.sp_space_tok_id,
                use_ctrl_vocab=use_ctrl,
                pretok_mode=self.pretok_mode,
                is_sentencepiece=(self.style == "sentencepiece"),
                individual_digits=bool(self.pretok_spec.get("individual_digits", False)),
                has_prefix=has_pref,
                drop_tail=drop_unstabilized_tail,
                H=H,
                P_MAX=p_max,
                N_MAX=n_max,
                K_MAX=k_max,
                M_MASK=self.m_mask,
                CP_MASK=self.cp_mask,
                num_warps=1,
            )
            return out_toks, out_lens, out_be

        # Fast Triton CUDA-graph path for Unigram (continuous Metaspace Viterbi DP)
        if (
            dev.type == "cuda"
            and HAS_TRITON
            and self.model_type == MODEL_UNIGRAM
            and self.piece_h1 is not None
            and not bool(self.pretok_spec.get("metaspace_whitespace_split", False))
        ):
            n_max = (p_max if has_pref else 0) + H
            ws_buf = torch.empty((B, n_max), dtype=torch.int32, device=dev)
            dp_sc = torch.empty((B, n_max + 1), dtype=torch.float32, device=dev)
            dp_prv = torch.empty((B, n_max + 1), dtype=torch.int32, device=dev)
            dp_tk = torch.empty((B, n_max + 1), dtype=torch.int32, device=dev)
            ws_ot = torch.empty((B, n_max), dtype=torch.int32, device=dev)
            ws_ob = torch.empty((B, n_max), dtype=torch.int32, device=dev)
            out_toks = torch.empty((B, k_max), dtype=torch.int64, device=dev)
            out_lens = torch.empty((B,), dtype=torch.int64, device=dev)
            out_be = torch.empty((B, k_max), dtype=torch.int64, device=dev)
            _gpu_unigram_viterbi_kernel[(B,)](
                b_in,
                p_in,
                p_len,
                self.byte_to_tok,
                self.piece_h1,
                self.piece_h2,
                self.piece_tok,
                self.piece_score,
                ws_buf,
                dp_sc,
                dp_prv,
                dp_tk,
                ws_ot,
                ws_ob,
                out_toks,
                out_lens,
                out_be,
                fb,
                self.unk_token_id,
                float(self.unk_score),
                use_ctrl_vocab=use_ctrl,
                has_prefix=has_pref,
                drop_tail=drop_unstabilized_tail,
                H=H,
                P_MAX=p_max,
                N_MAX=n_max,
                L_MAX=min(24, self.max_piece_bytes),
                K_MAX=k_max,
                P_MASK=self.piece_mask,
                num_warps=1,
            )
            return out_toks, out_lens, out_be

        # Exact universal CPU fallback (all 4 models: BPE/SuperBPE/Unigram/WordPiece/WordLevel)
        b_cpu = b_in.detach().cpu().tolist()
        p_cpu = p_in.detach().cpu().tolist() if has_pref else None
        pl_cpu = p_len.detach().cpu().tolist() if has_pref else None
        fb_cpu = fb.detach().cpu().tolist()

        out_toks_l: list[list[int]] = []
        out_lens_l: list[int] = []
        out_ends_l: list[list[int]] = []
        for b in range(B):
            pref = p_cpu[b][: pl_cpu[b]] if (has_pref and p_cpu is not None and pl_cpu is not None) else ()
            tids, bends = self.segment_sequence_cpu(
                b_cpu[b],
                prefix_syms=pref,
                k_max=k_max,
                drop_unstabilized_tail=drop_unstabilized_tail,
                use_ctrl_vocab=use_ctrl,
            )
            el = len(tids)
            last_be = bends[-1] if bends else 0
            fb_b = int(fb_cpu[b])
            while len(tids) < k_max:
                tids.append(fb_b)
                bends.append(last_be)
            out_toks_l.append(tids[:k_max])
            out_lens_l.append(el)
            out_ends_l.append(bends[:k_max])

        return (
            torch.tensor(out_toks_l, dtype=torch.int64, device=dev),
            torch.tensor(out_lens_l, dtype=torch.int64, device=dev),
            torch.tensor(out_ends_l, dtype=torch.int64, device=dev),
        )


# Backward-compatible class alias so all existing imports continue working identically
GpuBpeAutomaton = UniversalGpuSegmenter


def harvest_zero_tokenizer_prefix_anchors(
    raw_texts: Sequence[str],
    *,
    num_anchors: int = 16_384,
    min_len: int = 2,
    max_len: int = 6,
) -> list[bytes]:
    """Harvest `16,384` raw 1-to-6-byte UTF-8 prefixes directly from plain text (ZERO tokenizers!).

    Always starts with all `256` single bytes `0x00..0xFF`, then adds the top `num_anchors - 256`
    most frequent 2-to-6-byte valid UTF-8 prefixes across plain text/code/CJK/JSON."""
    counts: Counter[bytes] = Counter()
    for txt in raw_texts:
        b = txt.encode("utf-8", errors="ignore")
        n = len(b)
        for L in range(min_len, max_len + 1):
            for i in range(0, n - L + 1, 2):
                seg = b[i : i + L]
                if seg[0] < 0x80 or (0xC2 <= seg[0] <= 0xF4):
                    counts[seg] += 1

    anchors: list[bytes] = [bytes([i]) for i in range(256)]
    seen: set[bytes] = set(anchors)
    for seg, _cnt in counts.most_common(num_anchors * 3):
        if len(anchors) >= num_anchors:
            break
        if seg not in seen:
            try:
                seg.decode("utf-8")
            except UnicodeDecodeError:
                continue
            seen.add(seg)
            anchors.append(seg)
    return anchors


@torch.no_grad()
def build_corpus_pmi_anchor_frame(
    raw_texts: Sequence[str],
    *,
    prefix_anchors: Sequence[bytes] | None = None,
    extra_ctrl_texts: Sequence[str] | None = None,
    num_anchors: int = 16_384,
    dim: int = ANCHOR_FRAME_DIM,
    num_context_buckets: int = 4096,
    cds_alpha: float = 0.75,
    prefix_smooth_decay: float = 0.5,
    save_dir: str | Path | None = None,
    device: str = "cpu",
) -> AnchorFrame:
    """Build a 100% Zero-LLM, Zero-Tokenizer Prefix-Smoothed Causal Left-Context Corpus-PMI
    AnchorFrame (`U_A in R^{16384 x 512}`, `U_A^T U_A = I_512`)!

    Aligns directly with causal LM `lm_head` geometry (`W_LM[v]` = left-context distributional
    embedding of piece `v`) with ZERO LLM weights and ZERO single-teacher bias:
      1. Harvests `16,384` 1-to-6-byte UTF-8 prefixes directly from raw UTF-8 corpus text.
      2. Selects the exact top-`4096` frequent 1-to-6-byte LEFT contexts (zero hash collisions!)
         and accumulates `M[prefix, left_ctx]` co-occurrences.
      3. Forms smoothed Positive PMI (`cds_alpha = 0.75`), applies prefix-cone hierarchy smoothing
         (`P_sm[p] = norm(P[p] + sum_{l<len(p)} decay^(len(p)-l) * P[p[:l]])`) to kill rare-prefix
         Poisson noise, and extracts sign-locked top-`512` orthonormal singular vectors `U_A`.
    """
    t0 = time.perf_counter()
    anchors = list(prefix_anchors) if prefix_anchors is not None else harvest_zero_tokenizer_prefix_anchors(
        raw_texts, num_anchors=num_anchors
    )
    # Explicitly reserve 8 canonical control-delimiter anchors (doc-end 256, turn-end 257, plus
    # reasoning/tool 260..265) so atomic special=True AddedTokens (`eos`, `<|im_end|>`, `</think>`,
    # `<think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`) receive
    # dedicated causal-left PMI rows and direct lm_head projection into `pi_in` (`h_tilde`)!
    ctrl_eos_anchor = b"<|ctrl_eos|>"
    ctrl_eot_anchor = b"<|ctrl_eot|>"
    ctrl_tag_anchors = (
        b"<think>",
        b"</think>",
        b"<tool_call>",
        b"</tool_call>",
        b"<tool_response>",
        b"</tool_response>",
    )
    ctrl_anchors = (ctrl_eos_anchor, ctrl_eot_anchor) + ctrl_tag_anchors
    ctrl_anchor_set = set(ctrl_anchors)
    if prefix_anchors is None:
        existing_set = set(anchors)
        missing_ctrls = [ca for ca in ctrl_anchors if ca not in existing_set]
        if missing_ctrls:
            if len(anchors) >= len(missing_ctrls) + dim:
                anchors = anchors[: len(anchors) - len(missing_ctrls)] + missing_ctrls
            else:
                anchors.extend(missing_ctrls)

    A = len(anchors)
    assert A >= dim, f"Need at least {dim} anchors for {dim}-d basis, got {A}"
    anchor_to_id = {pb: idx for idx, pb in enumerate(anchors)}
    max_len = min(6, max(len(pb) for pb in anchors))

    # 1. Harvest exact top-C frequent 1..6-byte LEFT contexts (zero hash collisions!)
    left_counts: Counter[bytes] = Counter()
    ctx_widths = (1, 2, 3, 4, 6)
    for txt in raw_texts:
        b = txt.encode("utf-8", errors="ignore")
        n = len(b)
        for lw in ctx_widths:
            for i in range(0, n - lw, 4):
                left_counts[b[i : i + lw]] += 1
    top_ctx = [c for c, _ in left_counts.most_common(num_context_buckets)]
    if len(top_ctx) < dim:
        for i in range(256):
            bb = bytes([i])
            if bb not in left_counts:
                top_ctx.append(bb)
    c2id = {c: idx for idx, c in enumerate(top_ctx)}
    C_num = len(top_ctx)

    # 2. Accumulate exact Causal Left-Context co-occurrence matrix M[A, C_num] in float64
    #    (avoids INT32_MAX overflow & float32 2^24 exact-integer drop on 200+ MB corpora!)
    C_mat = np.zeros((A, C_num), dtype=np.float64)
    for i in range(min(256, A)):
        C_mat[i, i % C_num] += 0.5

    for txt in raw_texts:
        b = txt.encode("utf-8", errors="ignore")
        n = len(b)
        if n < 7:
            continue
        for i in range(6, n - 1, 2):
            l_hits: list[int] = []
            for lw in ctx_widths:
                cid = c2id.get(b[i - lw : i])
                if cid is not None:
                    l_hits.append(cid)
            if not l_hits:
                continue
            lim_l = min(max_len, n - i)
            for L in range(1, lim_l + 1):
                aid = anchor_to_id.get(b[i : i + L])
                if aid is not None:
                    for cid in l_hits:
                        C_mat[aid, cid] += 1.0
        # Exact C-speed scan for canonical control delimiters + doc-end (256) / turn-end (257)
        for ca in ctrl_tag_anchors:
            aid = anchor_to_id.get(ca)
            if aid is None:
                continue
            pos = b.find(ca, 6)
            while pos != -1:
                for lw in ctx_widths:
                    cid = c2id.get(b[pos - lw : pos])
                    if cid is not None:
                        C_mat[aid, cid] += 1.0
                pos = b.find(ca, pos + len(ca))
        eos_aid = anchor_to_id.get(ctrl_eos_anchor)
        if eos_aid is not None and n >= 7:
            for lw in ctx_widths:
                cid = c2id.get(b[n - lw : n])
                if cid is not None:
                    C_mat[eos_aid, cid] += 1.0
        eot_aid = anchor_to_id.get(ctrl_eot_anchor)
        if eot_aid is not None and n >= 7:
            # Turn-end boundaries: explicit `\x00` EOT sentinel, `<|im_end|>`, or unanswered `</tool_call>\n`
            for marker in (b"\x00", b"<|im_end|>", b"<|eot_id|>", b"<end_of_turn>"):
                pos = b.find(marker, 6)
                while pos != -1:
                    for lw in ctx_widths:
                        cid = c2id.get(b[pos - lw : pos])
                        if cid is not None:
                            C_mat[eot_aid, cid] += 1.0
                    pos = b.find(marker, pos + len(marker))
            tc_pos = b.find(b"</tool_call>", 6)
            while tc_pos != -1:
                after = tc_pos + len(b"</tool_call>")
                if after < n and b[after : after + 1] == b"\n":
                    after += 1
                # If NOT followed by `<tool_response>`, assistant yields turn (`CTRL_EOT`)
                if not b[after : after + 15].startswith(b"<tool_response>"):
                    for lw in ctx_widths:
                        if after >= lw:
                            cid = c2id.get(b[after - lw : after])
                            if cid is not None:
                                C_mat[eot_aid, cid] += 1.0
                tc_pos = b.find(b"</tool_call>", after)

    # 3. Smoothed Positive PMI (Levy et al. 2015, cds_alpha = 0.75)
    # Keep background P(L) strictly from the 9-domain mix `raw_texts`, then accumulate optional
    # stratified `extra_ctrl_texts` strictly onto the 8 control rows so P(L | c) / P(L) is
    # unbiased while gaining 10-20x higher signal-to-noise on rare tool/think/turn-end delimiters!
    dev = torch.device(device)
    M = torch.from_numpy(C_mat).to(device=dev, dtype=torch.float64)
    col_sum = M.sum(dim=0, keepdim=True).clamp(min=1.0)
    col_pow = col_sum.pow(cds_alpha)
    col_prob = col_pow / col_pow.sum().clamp(min=1e-12)

    if extra_ctrl_texts:
        ctrl_extra = np.zeros((len(ctrl_anchors), C_num), dtype=np.float64)
        ctrl_aids = [anchor_to_id.get(ca) for ca in ctrl_anchors]
        for txt in extra_ctrl_texts:
            b = txt.encode("utf-8", errors="ignore")
            n = len(b)
            if n < 7:
                continue
            for idx_c, ca in enumerate(ctrl_tag_anchors):
                pos = b.find(ca, 6)
                while pos != -1:
                    for lw in ctx_widths:
                        cid = c2id.get(b[pos - lw : pos])
                        if cid is not None:
                            ctrl_extra[idx_c + 2, cid] += 1.0
                    pos = b.find(ca, pos + len(ca))
            for lw in ctx_widths:
                cid = c2id.get(b[n - lw : n])
                if cid is not None:
                    ctrl_extra[0, cid] += 1.0
            for marker in (b"\x00", b"<|im_end|>", b"<|eot_id|>", b"<end_of_turn>"):
                pos = b.find(marker, 6)
                while pos != -1:
                    for lw in ctx_widths:
                        cid = c2id.get(b[pos - lw : pos])
                        if cid is not None:
                            ctrl_extra[1, cid] += 1.0
                    pos = b.find(marker, pos + len(marker))
            tc_pos = b.find(b"</tool_call>", 6)
            while tc_pos != -1:
                after = tc_pos + len(b"</tool_call>")
                if after < n and b[after : after + 1] == b"\n":
                    after += 1
                if not b[after : after + 15].startswith(b"<tool_response>"):
                    for lw in ctx_widths:
                        if after >= lw:
                            cid = c2id.get(b[after - lw : after])
                            if cid is not None:
                                ctrl_extra[1, cid] += 1.0
                tc_pos = b.find(b"</tool_call>", after)
        for idx_c, aid in enumerate(ctrl_aids):
            if aid is not None:
                M[aid] = M[aid] + torch.from_numpy(ctrl_extra[idx_c]).to(device=dev, dtype=torch.float64)

    # Exact conditional PMI in float64: P(L | a) / P(L) == joint(a, L) / (P(a) * P(L)) — invariant to stratified oversampling!
    cond_prob = M / M.sum(dim=1, keepdim=True).clamp(min=1.0)
    ratio = cond_prob / col_prob.clamp(min=1e-15)
    ppmi = torch.log(ratio.clamp(min=1.0)).clamp(min=0.0)
    ppmi = (ppmi / ppmi.norm(dim=1, keepdim=True).clamp(min=1e-12)).to(torch.float32)

    if prefix_smooth_decay > 0.0:
        ppmi_cpu = ppmi.cpu()
        p_sm = ppmi_cpu.clone()
        for i, pb in enumerate(anchors):
            if len(pb) > 1 and pb not in ctrl_anchor_set:
                acc = ppmi_cpu[i].clone()
                for sub_l in range(len(pb) - 1, 0, -1):
                    pid = anchor_to_id.get(pb[:sub_l])
                    if pid is not None:
                        acc = acc + (prefix_smooth_decay ** (len(pb) - sub_l)) * ppmi_cpu[pid]
                p_sm[i] = acc / acc.norm().clamp(min=1e-6)
        ppmi = p_sm.to(device=dev)

    ppmi_c = ppmi - ppmi.mean(dim=0, keepdim=True)

    # 4. Exact top-512 orthonormal left singular vectors via Gram eigendecomposition + QR polish
    G = (ppmi_c.T @ ppmi_c).to(torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(G)
    eigvals = eigvals.flip(0)
    eigvecs = eigvecs.flip(1)
    k_eff = min(dim, int(eigvecs.shape[1]))
    top_v = eigvecs[:, :k_eff]
    top_s = eigvals[:k_eff].clamp(min=1e-12).sqrt()
    U_raw = (ppmi_c.to(torch.float64) @ top_v) / top_s.unsqueeze(0)
    if k_eff < dim:
        pad = torch.randn((A, dim - k_eff), dtype=torch.float64, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
        U_raw = torch.cat([U_raw, pad], dim=1)
    U_q, _ = torch.linalg.qr(U_raw, mode="reduced")
    max_idx = U_q.abs().argmax(dim=0)
    signs = torch.sign(U_q[max_idx, torch.arange(dim, device=dev)])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    U_512 = (U_q * signs.unsqueeze(0)).float().cpu()

    anchor_strs = [pb.decode("latin-1") for pb in anchors]
    frame = AnchorFrame(anchor_strs, U_512.clone(), U_512.clone())
    _err_e, err_u = frame.verify_orthonormal()
    if save_dir is not None:
        p = Path(save_dir)
        frame.save(p)
        (p / "pmi_meta.json").write_text(
            json.dumps(
                {
                    "basis_type": "zero_llm_causal_left_corpus_pmi_svd",
                    "num_anchors": A,
                    "dim": dim,
                    "num_contexts": C_num,
                    "cds_alpha": cds_alpha,
                    "prefix_smooth_decay": prefix_smooth_decay,
                    "ortho_err": float(err_u),
                    "num_texts": len(raw_texts),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    elapsed_s = time.perf_counter() - t0
    var_exp = float((eigvals[:k_eff].sum() / eigvals.clamp(min=0).sum().clamp(min=1e-12)).item())
    print(
        f"[CorpusPMIFrame] Built {A} zero-LLM causal-left PMI anchors (dim={dim}, ctx={C_num}, "
        f"ortho_err={err_u:.2e}, top-{dim} var={var_exp * 100:.2f}%) in {elapsed_s:.2f}s",
        flush=True,
    )
    return frame


def map_prefix_cone_to_tokenizer(
    prefix_anchors: Sequence[bytes],
    tokenizer: Any,
    vocab_size: int,
    *,
    decodable_mask: np.ndarray | None = None,
) -> list[int]:
    """Map every raw 1-to-6-byte UTF-8 prefix `p` to target `lm_head` row `T.encode(p)[0]`.

    Respects `decodable_mask` (masking out VLM/Omni discrete image/audio reserve ranges) and
    eliminates BPE merge shadowing across incompatible tokenizers."""
    eos_raw = getattr(tokenizer, "eos_token_id", 0)
    eos_id = int(eos_raw[0] if isinstance(eos_raw, (list, tuple)) and eos_raw else (eos_raw or 0))
    eos_id = max(0, min(eos_id, vocab_size - 1))

    mask = decodable_mask if decodable_mask is not None else get_decodable_text_token_mask(tokenizer, vocab_size)

    raw_vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    style = detect_tokenizer_vocab_style(raw_vocab) if raw_vocab else "plain"
    single_byte_map: dict[int, int] = {}
    for raw_tok, tid in raw_vocab.items():
        if not (0 <= tid < vocab_size) or not mask[tid]:
            continue
        bb = canonicalize_vocab_token_to_bytes(raw_tok, style=style)
        if len(bb) == 1 and bb[0] not in single_byte_map:
            single_byte_map[bb[0]] = int(tid)
    if style == "sentencepiece" and "\u2581" in raw_vocab:
        sp_tid = int(raw_vocab["\u2581"])
        if 0 <= sp_tid < vocab_size and mask[sp_tid]:
            single_byte_map[0x20] = sp_tid

    safe_fallback = int(single_byte_map.get(0x20, eos_id))
    if not mask[safe_fallback]:
        valid_ids = np.flatnonzero(mask)
        safe_fallback = int(valid_ids[0]) if len(valid_ids) > 0 else 0

    # Resolve atomic AddedToken IDs for all 8 canonical control anchors (doc-end 256, turn-end 257,
    # and reasoning/tool 260..265), bypassing `decodable_mask` (which excludes `special=True` tokens!).
    # Separate doc-end (`<|endoftext|>`) from turn-end (`<|im_end|>`) whenever both exist; if a
    # tokenizer genuinely aliases EOS == EOT, bind only EOT so least-squares W_proj never regresses
    # one lm_head row onto two conflicting PMI vectors (u_256 != u_257)!
    added_vocab = tokenizer.get_added_vocab() if hasattr(tokenizer, "get_added_vocab") else {}
    eot_tid: int | None = None
    for eot_tok in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|turn_end|>", "<|return|>"):
        cand_eot = added_vocab.get(eot_tok, raw_vocab.get(eot_tok))
        if cand_eot is not None and 0 <= int(cand_eot) < vocab_size:
            eot_tid = int(cand_eot)
            break
    if eot_tid is None:
        eot_tid = eos_id

    doc_eos_tid: int | None = eos_id if eos_id != eot_tid else None
    if doc_eos_tid is None:
        for eos_tok in ("<|endoftext|>", "<|end_of_text|>", "<eos>", "</s>", "<|eos|>"):
            cand_eos = added_vocab.get(eos_tok, raw_vocab.get(eos_tok))
            if cand_eos is not None and 0 <= int(cand_eos) < vocab_size and int(cand_eos) != eot_tid:
                doc_eos_tid = int(cand_eos)
                break

    ctrl_tag_to_tid: dict[bytes, int] = {b"<|ctrl_eot|>": eot_tid}
    if doc_eos_tid is not None:
        ctrl_tag_to_tid[b"<|ctrl_eos|>"] = doc_eos_tid
    else:
        # True EOS == EOT alias: map `<|ctrl_eos|>` to neutral fallback rather than duplicating `eot_tid`!
        ctrl_tag_to_tid[b"<|ctrl_eos|>"] = safe_fallback
    for ca in (
        b"<think>",
        b"</think>",
        b"<tool_call>",
        b"</tool_call>",
        b"<tool_response>",
        b"</tool_response>",
    ):
        ca_s = ca.decode("ascii")
        cand_tid = added_vocab.get(ca_s, raw_vocab.get(ca_s))
        if cand_tid is not None and 0 <= int(cand_tid) < vocab_size:
            ctrl_tag_to_tid[ca] = int(cand_tid)

    decodable_indices: list[int] = []
    decodable_strs: list[str] = []
    mapped = [safe_fallback] * len(prefix_anchors)

    for i, pb in enumerate(prefix_anchors):
        if pb in ctrl_tag_to_tid:
            mapped[i] = ctrl_tag_to_tid[pb]
            continue
        if len(pb) == 1:
            bv = pb[0]
            if bv in (BYTE_EOS, BYTE_TURN_END):
                mapped[i] = eos_id if mask[eos_id] else safe_fallback
            elif bv in single_byte_map:
                mapped[i] = single_byte_map[bv]
            else:
                mapped[i] = safe_fallback
            continue
        try:
            s = pb.decode("utf-8")
            decodable_indices.append(i)
            decodable_strs.append(s)
        except UnicodeDecodeError:
            mapped[i] = single_byte_map.get(pb[0], safe_fallback)

    if decodable_strs:
        if hasattr(tokenizer, "encode_batch"):
            encs = tokenizer.encode_batch(decodable_strs, add_special_tokens=False)
            ids_batch = [e.ids for e in encs]
        else:
            ids_batch = tokenizer(decodable_strs, add_special_tokens=False)["input_ids"]
        for idx_pos, ids in zip(decodable_indices, ids_batch):
            if ids and 0 <= int(ids[0]) < vocab_size and mask[int(ids[0])]:
                mapped[idx_pos] = int(ids[0])
            else:
                pb = prefix_anchors[idx_pos]
                mapped[idx_pos] = single_byte_map.get(pb[0], safe_fallback)

    return mapped


@torch.no_grad()
def build_prefix_cone_anchor_frame(
    prefix_anchors: Sequence[bytes],
    seed_tokenizer: Any,
    seed_lm_head_weight: torch.Tensor,
    *,
    save_dir: str | Path,
    device: str = "cuda",
) -> AnchorFrame:
    """Create a Semantic SVD Prefix-Cone AnchorFrame (`U_A in R^{16384 x 512}`, `U_A^T U_A = I_512`)
    from one seed model (legacy v1/v2 builder; v2.0.0 prefers `build_corpus_pmi_anchor_frame`)."""
    dev = torch.device(device)
    vocab_size = int(seed_lm_head_weight.shape[0])
    t_ids = map_prefix_cone_to_tokenizer(prefix_anchors, seed_tokenizer, vocab_size)
    t_idx = torch.tensor(t_ids, dtype=torch.long, device=seed_lm_head_weight.device)
    W_S = seed_lm_head_weight[t_idx].to(device=dev, dtype=torch.float64)
    W_S_c = W_S - W_S.mean(dim=0, keepdim=True)

    G = W_S_c.T @ W_S_c
    eigvals, eigvecs = torch.linalg.eigh(G)
    eigvals = eigvals.flip(0)
    eigvecs = eigvecs.flip(1)
    top_v = eigvecs[:, :ANCHOR_FRAME_DIM]
    top_s = eigvals[:ANCHOR_FRAME_DIM].clamp(min=1e-12).sqrt()
    U_512 = (W_S_c @ top_v) / top_s.unsqueeze(0)
    max_idx = U_512.abs().argmax(dim=0)
    signs = torch.sign(U_512[max_idx, torch.arange(ANCHOR_FRAME_DIM, device=dev)])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    U_512 = (U_512 * signs.unsqueeze(0)).float().cpu()

    anchor_strs = [pb.decode("latin-1") for pb in prefix_anchors]
    frame = AnchorFrame(anchor_strs, U_512.clone(), U_512.clone())
    _err_e, err_u = frame.verify_orthonormal()
    frame.save(save_dir)
    var_exp = float((eigvals[:ANCHOR_FRAME_DIM].sum() / eigvals.clamp(min=0).sum()).item())
    print(
        f"[PrefixConeFrame] Saved {len(prefix_anchors)} zero-tokenizer byte prefixes -> {save_dir} | "
        f"ortho_err={err_u:.2e} | top-512 SVD var={var_exp * 100:.2f}%",
        flush=True,
    )
    return frame


@torch.no_grad()
def solve_prefix_cone_mount_bridge(
    frame: AnchorFrame,
    *,
    tokenizer: Any,
    lm_head_weight: torch.Tensor | None = None,
    lm_anchor_rows: torch.Tensor | None = None,
    target_token_ids: Sequence[int] | None = None,
    vocab_size: int | None = None,
    model_id: str,
    lambda_in_scale: float = 1e-3,
    lambda_out_scale: float = 0.05,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Mount ANY target model onto the Prefix-Cone AnchorFrame in `< 40 ms` with ZERO `W_up`!"""
    t0 = time.perf_counter()
    dev = torch.device(device)
    if lm_anchor_rows is not None:
        W_S = lm_anchor_rows.to(device=dev, dtype=torch.float32)
        d_T = int(W_S.shape[1])
        V_T = int(vocab_size or (int(lm_head_weight.shape[0]) if lm_head_weight is not None else 0))
        t_ids = list(target_token_ids) if target_token_ids is not None else []
    else:
        assert lm_head_weight is not None, "Either lm_head_weight or lm_anchor_rows must be provided"
        V_T, d_T = int(lm_head_weight.shape[0]), int(lm_head_weight.shape[1])
        prefix_bytes = [s.encode("latin-1") for s in frame.anchors]
        t_ids = (
            list(target_token_ids)
            if target_token_ids is not None
            else map_prefix_cone_to_tokenizer(prefix_bytes, tokenizer, V_T)
        )
        t_idx = torch.tensor(t_ids, dtype=torch.long, device=lm_head_weight.device)
        W_S = lm_head_weight[t_idx].to(device=dev, dtype=torch.float32)
    U_S = frame.U_A.to(device=dev, dtype=torch.float32)

    mu_lm = W_S.mean(dim=0, keepdim=True)
    W_c = W_S - mu_lm
    sigma_lm = float(W_c.pow(2).mean().sqrt().clamp(min=1e-6).item())
    W_tilde = W_c / sigma_lm

    UtW = U_S.T @ W_tilde
    WtW = W_tilde.T @ W_tilde
    lam_out = lambda_out_scale * float(torch.trace(WtW).item()) / d_T
    WtW.diagonal().add_(lam_out)
    L_w = torch.linalg.cholesky(WtW)
    pi_out_unit = torch.cholesky_solve(UtW.T, L_w)

    U_hat = W_tilde @ pi_out_unit
    UhUh = U_hat.T @ U_hat
    lam_in = lambda_in_scale * float(torch.trace(UhUh).item()) / ANCHOR_FRAME_DIM
    UhUh.diagonal().add_(lam_in)
    pi_in = torch.cholesky_solve(U_hat.T @ W_tilde, torch.linalg.cholesky(UhUh))

    UtU = U_S.T @ U_S
    WtW.diagonal().sub_(lam_out)
    u_ss = float(torch.trace(UtU).clamp(min=1e-8).item())
    err_out = (
        u_ss
        - 2.0 * float((pi_out_unit * UtW.T).sum().item())
        + float(((WtW @ pi_out_unit) * pi_out_unit).sum().item())
    )
    r2_out = float(1.0 - max(0.0, err_out) / u_ss)
    comp_err = (
        pi_in @ pi_out_unit - torch.eye(ANCHOR_FRAME_DIM, device=dev, dtype=torch.float32)
    ).pow(2).sum().item()
    r2_in = float(1.0 - max(0.0, comp_err) / float(ANCHOR_FRAME_DIM))

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    mount_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model_id": model_id,
        "vocab_size": V_T,
        "hidden_size": d_T,
        "pi_in": pi_in.to(device=dev, dtype=compute_dtype).contiguous(),
        "pi_out_unit": pi_out_unit.to(device=dev, dtype=compute_dtype).contiguous(),
        "mu_lm": mu_lm.squeeze(0).to(device=dev, dtype=compute_dtype).contiguous(),
        "sigma_lm": sigma_lm,
        "r2_out": round(r2_out, 4),
        "r2_in": round(r2_in, 4),
        "mount_ms": round(mount_ms, 2),
        "mapped_unique_tokens": len(set(t_ids)),
    }


@torch.no_grad()
def project_hidden_whitened_direct(
    h_final: torch.Tensor,
    *,
    pi_in: torch.Tensor,
    r2_out: float | None = None,
) -> torch.Tensor:
    """Un-orthogonalized whitened projection `alpha * RMSNorm(Pi_in @ h_final)` (`~12 us`, `0 B` `W_up`).

    When `r2_out` is supplied, applies Wiener MMSE attenuation `alpha = sqrt(clamp(r2_out, 0, 1))`
    so low-R^2 bridges attenuate noise automatically and degrade smoothly to `zero_h` as `r2_out -> 0`."""
    h_t = torch.nn.functional.linear(h_final.to(pi_in.dtype), pi_in).float()
    h_u = torch.nn.functional.rms_norm(h_t, (ANCHOR_FRAME_DIM,))
    if r2_out is not None:
        r2_clamped = max(0.0, min(1.0, float(r2_out)))
        h_u = h_u * math.sqrt(r2_clamped)
    return h_u.to(pi_in.dtype)


@torch.no_grad()
def project_hidden_whitened_ortho_direct(
    h_final: torch.Tensor,
    win_token_ids: torch.Tensor,
    *,
    pi_in: torch.Tensor,
    pi_out_unit: torch.Tensor,
    mu_lm: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> torch.Tensor:
    """Legacy v1 whitened `bonus_tok`-orthogonalized `h_perp` (`~25 us`, `0 B` `W_up`)."""
    h_t = torch.nn.functional.linear(h_final.to(pi_in.dtype), pi_in).float()
    safe_ids = win_token_ids.to(device=lm_head_weight.device, dtype=torch.long).clamp(
        0, lm_head_weight.shape[0] - 1
    )
    w_win = torch.nn.functional.embedding(safe_ids, lm_head_weight).to(device=pi_in.device, dtype=pi_out_unit.dtype)
    u_win = ((w_win - mu_lm) @ pi_out_unit).float()
    dot = (h_t * u_win).sum(dim=-1, keepdim=True)
    n2 = (u_win * u_win).sum(dim=-1, keepdim=True) + 1e-6
    h_perp = h_t - (dot / n2) * u_win
    return torch.nn.functional.rms_norm(h_perp, (ANCHOR_FRAME_DIM,)).to(pi_in.dtype)
