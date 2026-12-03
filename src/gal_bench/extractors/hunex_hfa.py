"""HuneX HFA ('HUNEXGGEFA10') + LenZuCompressor + Mahoyo .ctd/.chs extractor.

Supports:
- WITCH ON THE HOLY NIGHT / Mahoutsukai no Yoru (Steam PC edition)
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Any

from gal_bench.extractors.base import BaseExtractor, SceneBlock, ScriptLine

LENZU_MAGIC = b"LenZuCompressor\x00\x31\x00\x00\x00\x30\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"


def decompress_lenzu(data: bytes) -> bytes:
    """Decompress a HuneX LenZuCompressor payload into raw bytes."""
    if not data.startswith(LENZU_MAGIC):
        return data

    pos = len(LENZU_MAGIC)
    decomp_len, _crc_h, _crc_l, _reserved = struct.unpack_from("<IIII", data, pos)
    pos += 16

    _, huff_bc_raw, huff_bc_min, br_low_bc_x_upper, br_low_bc, br_base_dist = (
        struct.unpack_from("6B", data, pos)
    )
    pos += 6

    huff_bit_count = max(huff_bc_raw, huff_bc_min)
    first_real_entry = 1 << huff_bit_count
    index_bits = math.ceil(huff_bit_count / 8)
    index_bytes = math.ceil(index_bits / 8)

    entries_to_fill = int.from_bytes(data[pos : pos + index_bytes], "little")
    pos += index_bytes
    if entries_to_fill == 0:
        entries_to_fill = first_real_entry

    if first_real_entry * 4 < (index_bits + 4) * entries_to_fill:
        entries_to_fill = first_real_entry
        raw_weights = struct.unpack_from(f"<{entries_to_fill}I", data, pos)
        pos += entries_to_fill * 4
        weights = list(enumerate(raw_weights))
    else:
        weights = []
        for _ in range(entries_to_fill):
            idx = int.from_bytes(data[pos : pos + index_bytes], "little")
            pos += index_bytes
            w = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            weights.append((idx, w))

    # Build weighted Huffman tree with invert=True (matching HuneX LenZu tie-breaking)
    # Parallel arrays for fast Python decoding: val[i] >= 0 for leaf, -1 for internal
    nb_leafs = len(weights)
    vals: list[int] = [idx for idx, _ in weights]
    wts: list[int] = [w for _, w in weights]
    parents: list[int] = [-1] * nb_leafs
    c0: list[int] = [-1] * nb_leafs
    c1: list[int] = [-1] * nb_leafs

    total_weight = sum(wts)
    max_entries = ((first_real_entry + 1) * first_real_entry) >> 1

    for i in range(nb_leafs, max_entries):
        min0 = -1
        min1 = -1
        w0 = 0
        w1 = 0
        for j in range(i):
            w = wts[j]
            if w == 0 or parents[j] != -1:
                continue
            if min0 == -1 or w < w0:
                min1, w1 = min0, w0
                min0, w0 = j, w
            elif min1 == -1 or w < w1:
                min1, w1 = j, w
        if min0 == -1:
            break
        # invert=True swaps child0 and child1
        left_child, right_child = min1, min0
        p_idx = len(vals)
        vals.append(-1)
        pw = (wts[left_child] if left_child != -1 else 0) + (
            wts[right_child] if right_child != -1 else 0
        )
        wts.append(pw)
        parents.append(-1)
        c0.append(left_child)
        c1.append(right_child)
        if left_child != -1:
            parents[left_child] = p_idx
        if right_child != -1:
            parents[right_child] = p_idx
        if pw >= total_weight:
            break

    root = len(vals) - 1

    # Fast MSB-first bit reader over bytes
    src = data
    src_len = len(src)
    bit_buf = 0
    bit_cnt = 0

    def read_bits(nbits: int) -> int:
        nonlocal pos, bit_buf, bit_cnt
        while bit_cnt < nbits:
            b = src[pos] if pos < src_len else 0
            pos += 1
            bit_buf = (bit_buf << 8) | b
            bit_cnt += 8
        bit_cnt -= nbits
        return (bit_buf >> bit_cnt) & ((1 << nbits) - 1)

    def decode_sym() -> int:
        nonlocal pos, bit_buf, bit_cnt
        node = root
        while vals[node] == -1:
            if bit_cnt == 0:
                b = src[pos] if pos < src_len else 0
                pos += 1
                bit_buf = b
                bit_cnt = 8
            bit_cnt -= 1
            bit = (bit_buf >> bit_cnt) & 1
            node = c1[node] if bit else c0[node]
        return vals[node]

    out = bytearray(decomp_len)
    dst = 0
    while dst < decomp_len and (pos < src_len or bit_cnt > 0):
        # read 1 bit for isBackRef
        if bit_cnt == 0:
            bit_buf = src[pos] if pos < src_len else 0
            pos += 1
            bit_cnt = 8
        bit_cnt -= 1
        is_backref = (bit_buf >> bit_cnt) & 1

        length = decode_sym()
        if is_backref:
            length += br_base_dist
            dist_hi = decode_sym()
            dist_lo = read_bits(br_low_bc) if br_low_bc > 0 else 0
            distance = (dist_lo | (dist_hi << br_low_bc)) + br_base_dist
            src_idx = dst - distance
            end_dst = min(dst + length, decomp_len)
            if length <= distance and src_idx >= 0:
                out[dst:end_dst] = out[src_idx : src_idx + (end_dst - dst)]
                dst = end_dst
            else:
                while dst < end_dst:
                    out[dst] = out[src_idx] if src_idx >= 0 else 0
                    dst += 1
                    src_idx += 1
        else:
            count = length + 1
            end_dst = min(dst + count, decomp_len)
            while dst < end_dst:
                out[dst] = read_bits(8)
                dst += 1

    return bytes(out[:decomp_len])


def read_hfa_entries(hfa_path: Path) -> dict[str, bytes]:
    """Read all entries from a HuneX 'HUNEXGGEFA10' .hfa archive (raw bytes)."""
    with hfa_path.open("rb") as fp:
        sig = fp.read(12)
        if sig != b"HUNEXGGEFA10":
            raise ValueError(f"Unsupported HFA signature {sig!r} in {hfa_path}")
        count = struct.unpack("<I", fp.read(4))[0]
        data_start = 16 + count * 128
        meta: list[tuple[str, int, int]] = []
        for _ in range(count):
            rec = fp.read(128)
            name = rec[:96].split(b"\x00", 1)[0].decode("ascii", "replace")
            offset, size = struct.unpack_from("<II", rec, 96)
            meta.append((name, offset, size))
        out: dict[str, bytes] = {}
        for name, offset, size in meta:
            fp.seek(data_start + offset)
            out[name] = fp.read(size)
        return out


# --- Mahoyo script_text_ja.ctd + .chs scene-indexed parser ---

# Mahoyo ruby format: <base|reading> or <base|@p-23/reading>
_MAHOYO_RUBY_RE = re.compile(r"<([^|>]+)\|(?:@p-?\d+/)?([^>]+)>")
_MAHOYO_INLINE_CTRL_RE = re.compile(r"@[a-zA-Z0-9_.\-/]+|\^")
_MAHOYO_JP_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff「」『』]")
_MAHOYO_DOLLAR_ID_RE = re.compile(rb"\$(\d{6})\x00")


def _clean_mahoyo_text(raw: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Clean Mahoyo inline tags/ruby into (pure_text, tagged_text, ruby_pairs)."""
    rubies: list[tuple[str, str]] = []
    tagged = raw.strip()

    def _sub_ruby(m: re.Match[str]) -> str:
        base, reading = m.group(1), m.group(2)
        rubies.append((base, reading))
        return base

    pure = _MAHOYO_RUBY_RE.sub(_sub_ruby, tagged)
    pure = _MAHOYO_INLINE_CTRL_RE.sub("", pure)
    pure = pure.replace("\u3000", " ").strip()
    pure = re.sub(r" {2,}", " ", pure)
    return pure, tagged, rubies


def _infer_mahoyo_route(scene_name: str) -> str:
    s = scene_name.lower()
    m = re.match(r"^([0-9a-f])_", s)
    if m:
        ch_num = int(m.group(1), 16)
        return f"CH{ch_num:02d}"
    if s.startswith("teatime"):
        return "TEATIME"
    if s.startswith("wik"):
        return "EXTRA_WIK"
    return "MAIN"


def _extract_chs_text_ids(chs_bytes: bytes) -> list[int]:
    """Extract ordered $NNNNNN text-line IDs referenced by opcode 0x140 in a Mahoyo .chs script."""
    if not chs_bytes.startswith(b"HunexCompiledScriptVer1.00\x00"):
        return []
    base = 0x30
    n = len(chs_bytes)
    ids: list[int] = []
    # Walk 4-byte aligned words looking for [op=0x03, str_off] followed shortly by op=0x140
    # Even simpler and exact: parse opcode 0x03 pushes directly in execution order!
    seen_ids: set[int] = set()
    str_pool_start = n
    pos = base
    while pos + 4 <= min(str_pool_start, n):
        op = struct.unpack_from("<I", chs_bytes, pos)[0]
        pos += 4
        if op == 0x00000003 and pos + 4 <= n:
            rel_off = struct.unpack_from("<I", chs_bytes, pos)[0]
            pos += 4
            abs_off = base + rel_off
            if pos <= abs_off < n:
                if abs_off < str_pool_start:
                    str_pool_start = abs_off
                end = chs_bytes.find(b"\x00", abs_off)
                if end != -1:
                    s = chs_bytes[abs_off:end]
                    if len(s) == 7 and s[0:1] == b"$" and s[1:].isdigit():
                        tid = int(s[1:])
                        if tid not in seen_ids:
                            seen_ids.add(tid)
                            ids.append(tid)
        elif op in (0, 1, 2, 8, 9, 10, 11):
            pos += 4
        elif op == 0x7F:
            pos += 8
    return ids


def _mahoyo_scene_sort_key(item: tuple[int, str, bytes]) -> tuple[int, int, int, str]:
    group_ord, name, _ = item
    stem = Path(name).stem.lower()
    m = re.match(r"^([0-9a-f])_(\d+)([a-z]?)", stem)
    if m:
        return (group_ord, int(m.group(1), 16), int(m.group(2)), m.group(3))
    m2 = re.match(r"^teatime(\d+)([a-z]?)", stem)
    if m2:
        return (group_ord, int(m2.group(1)), 0, m2.group(2))
    return (group_ord, 999, 0, stem)


class HunexHfaExtractor(BaseExtractor):
    """Extractor for HuneX HFA games (WITCH ON THE HOLY NIGHT Steam)."""

    engine_name = "hunex_hfa"

    def extract(
        self,
        game_dir: Path,
        work_code: str,
        options: dict[str, Any] | None = None,
    ) -> list[SceneBlock]:
        opts = options or {}
        text_hfa = game_dir / opts.get("text_hfa", "data00200.hfa")
        text_entry = opts.get("text_entry", "script_text_ja.ctd")
        script_hfas: list[str] = opts.get(
            "script_hfas", ["data01100.hfa", "data01200.hfa", "data01300.hfa"]
        )

        text_entries = read_hfa_entries(text_hfa)
        if text_entry not in text_entries:
            raise FileNotFoundError(f"{text_entry} not found in {text_hfa}")
        ctd_lines = (
            decompress_lenzu(text_entries[text_entry])
            .decode("utf-8", errors="replace")
            .splitlines()
        )

        # Collect all .chs scenario scripts in canonical group order
        chs_items: list[tuple[int, str, bytes]] = []
        for g_idx, hfa_name in enumerate(script_hfas):
            hfa_path = game_dir / hfa_name
            if not hfa_path.exists():
                continue
            for name, raw in read_hfa_entries(hfa_path).items():
                if name.lower().endswith(".chs"):
                    chs_items.append((g_idx, name, raw))

        chs_items.sort(key=_mahoyo_scene_sort_key)

        scenes: list[SceneBlock] = []
        used_line_ids: set[int] = set()
        scene_idx = 0

        for _, name, raw in chs_items:
            chs_bytes = decompress_lenzu(raw)
            text_ids = _extract_chs_text_ids(chs_bytes)
            if not text_ids:
                continue
            stem = Path(name).stem
            lines: list[ScriptLine] = []
            line_no = 0
            for tid in text_ids:
                if tid in used_line_ids or tid < 0 or tid >= len(ctd_lines):
                    continue
                used_line_ids.add(tid)
                raw_txt = ctd_lines[tid]
                pure, tagged, rubies = _clean_mahoyo_text(raw_txt)
                if not pure or not _MAHOYO_JP_RE.search(pure):
                    continue
                line_no += 1
                lines.append(
                    ScriptLine(
                        line_no=line_no,
                        speaker=None,
                        text_pure=pure,
                        text_tagged=f"<id={tid:06d}>" + tagged,
                        ruby_pairs=rubies,
                        raw_tags=[f"<id={tid:06d}>"],
                    )
                )
            if lines:
                scene_idx += 1
                scenes.append(
                    SceneBlock(
                        work_code=work_code,
                        scene_id=f"S{scene_idx:03d}",
                        route_code=_infer_mahoyo_route(stem),
                        title=stem,
                        source_file=f"{name}",
                        lines=lines,
                    )
                )

        return scenes
