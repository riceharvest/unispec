"""Lossless, collision-free `vocab_bytes` extraction & `is_eos_lut[V]` for any tokenizer.

Supports:
  - Native raw-byte APIs (`decode_single_token_bytes` on tiktoken / custom codecs)
  - Black-box anchored detokenization (`decode([anchor, v]) - decode([anchor])`)
  - SentencePiece `<0xXX>` byte-fallback tokens -> exact single raw byte
  - GPT-2 256-char byte-unicode reversal (Llama-3, Qwen, DeepSeek, GPT-2/4 BPE)
  - Canonical `b"\\xff<eos>"` sentinel for all `eos_token_ids` + `is_eos_lut: bool[V]`
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

import torch

CANONICAL_EOS_SENTINEL: bytes = b"\xff<eos>"
_HEX_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _build_gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B: dict[str, int] = _build_gpt2_unicode_to_bytes()


def _decode_gpt2_byte_unicode(piece: str) -> bytes | None:
    if not piece:
        return None
    out = bytearray()
    for ch in piece:
        b = _GPT2_U2B.get(ch)
        if b is None:
            return None
        out.append(b)
    return bytes(out)


@dataclass
class VocabTable:
    """Mounted vocabulary artifacts derived purely from `vocab_bytes` & `eos_token_ids`."""

    vocab_bytes: list[bytes]
    eos_token_ids: list[int]
    is_eos_lut: torch.Tensor  # bool[V] on target device

    @property
    def vocab_size(self) -> int:
        return len(self.vocab_bytes)

    @property
    def primary_eos_id(self) -> int:
        return int(self.eos_token_ids[0]) if self.eos_token_ids else -1


def build_vocab_table(
    vocab_bytes: Sequence[bytes],
    eos_token_ids: Sequence[int],
    *,
    device: torch.device | str = "cpu",
) -> VocabTable:
    vb = list(vocab_bytes)
    V = len(vb)
    eos = sorted({int(x) for x in eos_token_ids if 0 <= int(x) < V})
    is_eos = torch.zeros(V, dtype=torch.bool, device=device)
    if eos:
        is_eos[torch.tensor(eos, dtype=torch.long, device=device)] = True
    return VocabTable(vocab_bytes=vb, eos_token_ids=eos, is_eos_lut=is_eos)


def extract_vocab_bytes(
    tokenizer: Any,
    *,
    vocab_size: int | None = None,
    eos_token_ids: Sequence[int] | None = None,
) -> tuple[list[bytes], list[int]]:
    """Extract lossless, collision-free `vocab_bytes` (`len == V`) from any tokenizer object."""
    if vocab_size is None:
        v_attr = int(getattr(tokenizer, "vocab_size", 0) or 0)
        v_len = len(tokenizer) if hasattr(tokenizer, "__len__") else 0
        vocab_size = max(v_attr, v_len)
    V = int(vocab_size)

    eos_set: set[int] = set()
    if eos_token_ids is not None:
        eos_set.update(int(x) for x in eos_token_ids if 0 <= int(x) < V)
    else:
        raw_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, int) and 0 <= raw_eos < V:
            eos_set.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_set.update(int(x) for x in raw_eos if 0 <= int(x) < V)

    special_ids: set[int] = set(int(x) for x in getattr(tokenizer, "all_special_ids", []) if 0 <= int(x) < V)

    anchor_id = 0
    if hasattr(tokenizer, "encode"):
        try:
            enc = tokenizer.encode("A", add_special_tokens=False)
            if enc and 0 <= int(enc[0]) < V:
                anchor_id = int(enc[0])
        except Exception:
            anchor_id = 0

    anchor_str = ""
    if hasattr(tokenizer, "decode"):
        try:
            anchor_str = tokenizer.decode([anchor_id], skip_special_tokens=False)
        except Exception:
            anchor_str = ""

    raw_byte_fn = getattr(tokenizer, "decode_single_token_bytes", None)
    id_to_tok_fn = getattr(tokenizer, "convert_ids_to_tokens", None)

    vocab_bytes: list[bytes] = []
    seen_non_eos: dict[bytes, int] = {}

    for v in range(V):
        if v in eos_set:
            vocab_bytes.append(CANONICAL_EOS_SENTINEL)
            continue

        piece_str: str | None = None
        if callable(id_to_tok_fn):
            try:
                p = id_to_tok_fn(v)
                if isinstance(p, bytes):
                    piece_str = p.decode("latin1")
                elif isinstance(p, str):
                    piece_str = p
            except Exception:
                piece_str = None

        if v in special_ids and piece_str:
            low = piece_str.lower()
            if any(k in low for k in ("image_soft_token", "image_pad", "vision_pad", "video_pad", "<image>")):
                # Never draftable in VocabByteTrie (multimodal placeholder token)
                vocab_bytes.append(b"")
                continue
            b = b"\xff<special:" + piece_str.encode("utf-8", errors="replace") + b">"
        else:
            b = b""
            if callable(raw_byte_fn):
                try:
                    raw = raw_byte_fn(v)
                    if isinstance(raw, (bytes, bytearray)) and len(raw) > 0:
                        b = bytes(raw)
                except Exception:
                    b = b""

            if not b and hasattr(tokenizer, "decode"):
                try:
                    joined = tokenizer.decode([anchor_id, v], skip_special_tokens=False)
                    diff = (
                        joined[len(anchor_str) :]
                        if anchor_str and joined.startswith(anchor_str)
                        else tokenizer.decode([v], skip_special_tokens=False)
                    )
                    if diff and ("\ufffd" not in diff):
                        b = diff.encode("utf-8")
                except Exception:
                    b = b""

            if not b and piece_str:
                m = _HEX_BYTE_RE.match(piece_str)
                if m is not None:
                    b = bytes([int(m.group(1), 16)])
                else:
                    gpt2_b = _decode_gpt2_byte_unicode(piece_str)
                    if gpt2_b is not None:
                        b = gpt2_b
                    else:
                        b = b"\xff<raw:" + piece_str.encode("utf-8", errors="replace") + b">"

            if not b:
                b = f"\xff<id:{v}>".encode("latin1")

        if b in seen_non_eos:
            tag = (piece_str or f"id:{v}").encode("utf-8", errors="replace")
            b = b"\xff<dup:" + str(v).encode("ascii") + b":" + tag + b">"
        seen_non_eos[b] = v
        vocab_bytes.append(b)

    return vocab_bytes, sorted(eos_set)
