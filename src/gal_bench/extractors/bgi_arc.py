"""BGI / Ethornell (BURIKO ARC20 + DSC FORMAT 1.00 + BurikoCompiledScriptVer1.00) extractor.

Supports:
- Subarashiki Hibi 15th Anniversary (素晴らしき日々15th)
- H2O / Sakura no Uta (original BGI edition)
"""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any

from gal_bench.extractors.base import BaseExtractor, SceneBlock, ScriptLine


def _bgi_update_key(key: int) -> tuple[int, int]:
    """BGI LCG PRNG step used to decrypt DSC 1.00 Huffman code lengths.

    Note the exact Ethornell x86 carry behavior: rnd returns (v1 & 0x7FFF)
    computed before adding +1 to the low 16 bits, while new_key includes the carry.
    """
    v0 = 20021 * (key & 0xFFFF)
    v1 = (20021 * (key >> 16) + 346 * (key & 0xFFFF) + (v0 >> 16)) & 0xFFFF
    new_key = (((v1 << 16) + (v0 & 0xFFFF)) + 1) & 0xFFFFFFFF
    return new_key, v1 & 0x7FFF


def decompress_bgi_dsc(data: bytes) -> bytes:
    """Decompress a BGI 'DSC FORMAT 1.00\\x00' payload."""
    if not data.startswith(b"DSC FORMAT 1.00\x00"):
        return data

    key, unpacked_size, dec_count, _ = struct.unpack_from("<IIII", data, 16)
    pos = 32

    # Read and decrypt 512 Huffman code lengths
    lengths: list[tuple[int, int]] = []
    for sym in range(512):
        key, rnd = _bgi_update_key(key)
        code_len = (data[pos + sym] - (rnd & 0xFF)) & 0xFF
        if code_len != 0:
            lengths.append((code_len, sym))
    pos += 512

    # Build canonical Huffman decoding binary tree (children[node] = [left, right], value[node])
    lengths.sort(key=lambda x: (x[0], x[1]))

    # Tree arrays: node 0 is root. Negative or >=0 leaf value stored separately.
    left: list[int] = [-1]
    right: list[int] = [-1]
    leaf_val: list[int] = [-1]

    def alloc_node() -> int:
        idx = len(left)
        left.append(-1)
        right.append(-1)
        leaf_val.append(-1)
        return idx

    # Standard BGI canonical tree construction by depth
    nodes_at_depth: list[int] = [0]
    cur_depth = 0
    idx = 0
    n_syms = len(lengths)
    while idx < n_syms:
        depth = lengths[idx][0]
        while cur_depth < depth:
            next_nodes: list[int] = []
            for parent in nodes_at_depth:
                lchild = alloc_node()
                rchild = alloc_node()
                left[parent] = lchild
                right[parent] = rchild
                next_nodes.append(lchild)
                next_nodes.append(rchild)
            nodes_at_depth = next_nodes
            cur_depth += 1

        # Assign symbols at this depth to leftmost available nodes
        used = 0
        while idx < n_syms and lengths[idx][0] == depth:
            node = nodes_at_depth[used]
            leaf_val[node] = lengths[idx][1]
            used += 1
            idx += 1
        nodes_at_depth = nodes_at_depth[used:]

    # Bit reader (MSB first)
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

    out = bytearray(unpacked_size)
    dst = 0
    for _ in range(dec_count):
        node = 0
        while leaf_val[node] == -1:
            if bit_cnt == 0:
                b = src[pos] if pos < src_len else 0
                pos += 1
                bit_buf = b
                bit_cnt = 8
            bit_cnt -= 1
            bit = (bit_buf >> bit_cnt) & 1
            node = right[node] if bit else left[node]
        sym = leaf_val[node]
        if sym < 256:
            if dst < unpacked_size:
                out[dst] = sym
                dst += 1
        else:
            match_len = (sym & 0xFF) + 2
            match_dist = read_bits(12) + 2
            src_idx = dst - match_dist
            for _ in range(match_len):
                if dst >= unpacked_size:
                    break
                out[dst] = out[src_idx] if src_idx >= 0 else 0
                dst += 1
                src_idx += 1

    return bytes(out[:dst])


def read_bgi_arc20(arc_path: Path) -> list[tuple[str, bytes]]:
    """Read and decompress all entries from a BGI 'BURIKO ARC20' archive."""
    with arc_path.open("rb") as fp:
        sig = fp.read(12)
        if sig != b"BURIKO ARC20":
            raise ValueError(f"Unsupported BGI archive signature {sig!r} in {arc_path}")
        count = struct.unpack("<I", fp.read(4))[0]
        entries: list[tuple[str, int, int]] = []
        for _ in range(count):
            rec = fp.read(128)
            name = rec[:96].split(b"\x00", 1)[0].decode("cp932", "replace")
            offset, size = struct.unpack_from("<II", rec, 96)
            entries.append((name, offset, size))
        data_start = 16 + count * 128
        results: list[tuple[str, bytes]] = []
        for name, offset, size in entries:
            fp.seek(data_start + offset)
            raw = fp.read(size)
            if raw.startswith(b"DSC FORMAT 1.00\x00"):
                raw = decompress_bgi_dsc(raw)
            results.append((name, raw))
        return results


# --- BurikoCompiledScriptVer1.00 Parser ---

_BGI_RUBY_RE = re.compile(r"<r([^>]+)>([^<]*)</r>|《([^》]+)》")
_BGI_CTRL_RE = re.compile(r"<[^>]+>")
_BGI_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff「」『』！？。、…―]")
_BGI_SKIP_STR_RE = re.compile(
    r"^[A-Za-z0-9_.\-/\\:@#%\[\](),+*?!;=\s]+$"
)


def _clean_bgi_text(raw_text: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Convert BGI raw text with formatting tags into (pure_text, tagged_text, ruby_pairs)."""
    tagged = raw_text.replace("\r\n", "<br/>").replace("\n", "<br/>")
    rubies: list[tuple[str, str]] = []

    def _sub_ruby(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            reading, base = m.group(1), m.group(2)
            rubies.append((base, reading))
            return base
        return ""

    pure = _BGI_RUBY_RE.sub(_sub_ruby, raw_text)
    pure = _BGI_CTRL_RE.sub("", pure)
    pure = pure.replace("\r\n", "").replace("\n", "").strip()
    return pure, tagged.strip(), rubies


def _read_cstr_cp932(buf: bytes, offset: int) -> str | None:
    if offset < 0 or offset >= len(buf):
        return None
    end = buf.find(b"\x00", offset)
    if end == -1:
        end = len(buf)
    raw = buf[offset:end]
    if not raw:
        return None
    try:
        return raw.decode("cp932")
    except UnicodeDecodeError:
        return raw.decode("cp932", errors="replace")


def parse_bgi_script(
    script_bytes: bytes,
    work_code: str,
    source_file: str,
    scene_index: int,
    route_code: str,
) -> SceneBlock:
    """Parse a BurikoCompiledScriptVer1.00 binary into a SceneBlock.

    Walks the 32-bit opcode stream tracking pushed string pointers (opcode 0x03)
    and text-display commands (0x140) / choice commands (0x143/0x144) / voice calls.
    """
    if script_bytes.startswith(b"BurikoCompiledScriptVer1.00\x00"):
        hdr_extra = struct.unpack_from("<I", script_bytes, 28)[0]
        code_start = 28 + hdr_extra
    else:
        code_start = 0

    body = script_bytes[code_start:]
    body_len = len(body)

    # Locate the string pool boundary: smallest valid offset referenced by opcode 0x03
    # Scan 32-bit words sequentially until reaching the string pool.
    str_pool_start = body_len
    pos = 0
    lines: list[ScriptLine] = []
    line_no = 0
    str_stack: list[tuple[int, str]] = []
    pending_voice: str | None = None

    while pos + 4 <= min(str_pool_start, body_len):
        op = struct.unpack_from("<I", body, pos)[0]
        pos += 4

        if op == 0x00000003:  # push string literal offset
            if pos + 4 > body_len:
                break
            str_off = struct.unpack_from("<I", body, pos)[0]
            pos += 4
            if pos <= str_off < body_len:
                if str_off < str_pool_start:
                    str_pool_start = str_off
                s = _read_cstr_cp932(body, str_off)
                if s is not None:
                    str_stack.append((str_off, s))
                    # Detect voice asset filename pushed shortly before text display
                    if re.match(r"^[A-Za-z0-9_]{3,24}$", s) and re.search(r"\d{3,}", s):
                        if any(
                            s.lower().startswith(p)
                            for p in ("vo", "v_", "cv", "sub", "yuki", "taku", "zaku", "kimi", "kaga", "has", "mami", "tomo", "shiro", "ay")
                        ) or re.match(r"^[a-z]{2,6}_\d{3,}", s.lower()):
                            pending_voice = s
        elif op == 0x00000000 or op == 0x00000001 or op == 0x00000002 or op == 0x00000008 or op == 0x00000009 or op == 0x0000000A or op == 0x0000000B:
            # 1-arg 32-bit immediate instructions (push int, push offset, jump, etc.)
            pos += 4
        elif op == 0x0000007F:
            # Line info (file string + line number)
            if pos + 8 <= body_len:
                str_off = struct.unpack_from("<I", body, pos)[0]
                if pos + 8 <= str_off < body_len and str_off < str_pool_start:
                    str_pool_start = str_off
            pos += 8
        elif op in (0x00000140, 0x00000160):
            # Text output command: 0x140 = ADV dialogue/narration, 0x160 = NVL full-screen text
            jp_candidates = [
                s for _, s in str_stack[-4:]
                if _BGI_JP_CHAR_RE.search(s) and not _BGI_SKIP_STR_RE.match(s)
            ]
            if jp_candidates:
                if op == 0x00000140 and len(jp_candidates) >= 2:
                    a, b = jp_candidates[-2], jp_candidates[-1]
                    if len(b) > len(a) and len(a) <= 20 and not any(ch in a for ch in "。！？「」"):
                        speaker, raw_txt = a, b
                    elif len(a) > len(b) and len(b) <= 20 and not any(ch in b for ch in "。！？「」"):
                        speaker, raw_txt = b, a
                    else:
                        speaker, raw_txt = None, jp_candidates[-1]
                else:
                    speaker, raw_txt = None, jp_candidates[-1]

                pure, tagged, rubies = _clean_bgi_text(raw_txt)
                if pure:
                    line_no += 1
                    tags: list[str] = []
                    if pending_voice:
                        tags.append(f"<vo={pending_voice}>")
                        tagged = f"<vo={pending_voice}>" + tagged
                    if op == 0x00000160:
                        tags.append("<nvl/>")
                        tagged = "<nvl/>" + tagged
                    lines.append(
                        ScriptLine(
                            line_no=line_no,
                            speaker=speaker.strip() if speaker else None,
                            text_pure=pure,
                            text_tagged=tagged,
                            voice_id=pending_voice,
                            ruby_pairs=rubies,
                            raw_tags=tags,
                        )
                    )
            str_stack.clear()
            pending_voice = None
        elif op in (0x00000143, 0x00000144, 0x00000145):
            # Choice / selection menu strings
            for _, s in str_stack[-6:]:
                if _BGI_JP_CHAR_RE.search(s) and not _BGI_SKIP_STR_RE.match(s):
                    pure, tagged, rubies = _clean_bgi_text(s)
                    if pure:
                        line_no += 1
                        lines.append(
                            ScriptLine(
                                line_no=line_no,
                                speaker="CHOICE",
                                text_pure=f"[選択肢] {pure}",
                                text_tagged=f"<select>{tagged}</select>",
                                ruby_pairs=rubies,
                                is_choice=True,
                            )
                        )
            str_stack.clear()
        elif op == 0x0000001B:
            # Return / end of function
            str_stack.clear()

    # Fallback if a script uses custom syscall opcodes (e.g., BGI variant): scan string pool directly
    if not lines and str_pool_start < body_len:
        cur = str_pool_start
        while cur < body_len:
            end = body.find(b"\x00", cur)
            if end == -1:
                break
            raw = body[cur:end]
            cur = end + 1
            if not raw:
                continue
            s = raw.decode("cp932", errors="replace")
            if _BGI_JP_CHAR_RE.search(s) and not _BGI_SKIP_STR_RE.match(s):
                pure, tagged, rubies = _clean_bgi_text(s)
                if pure:
                    line_no += 1
                    lines.append(
                        ScriptLine(
                            line_no=line_no,
                            speaker=None,
                            text_pure=pure,
                            text_tagged=tagged,
                            ruby_pairs=rubies,
                        )
                    )

    return SceneBlock(
        work_code=work_code,
        scene_id=f"S{scene_index:03d}",
        route_code=route_code,
        title=source_file,
        source_file=source_file,
        lines=lines,
    )


def _infer_bgi_route(work_code: str, arc_name: str, entry_name: str) -> str:
    if work_code == "SUB":
        m = re.match(r"^(\d+)[-_]", entry_name)
        if m:
            ch_map = {
                "1": "CH1_DTRH1",
                "2": "CH2_DTRH2",
                "3": "CH3_INVENT",
                "4": "CH4_INSECT",
                "5": "CH5_JABBER1",
                "6": "CH6_DREAMED",
                "7": "CH7_JABBER2",
                "8": "CH8_END",
            }
            return ch_map.get(m.group(1), f"CH{m.group(1)}")
        arc_num = re.sub(r"[^0-9]", "", arc_name)
        return f"ARC_{arc_num}" if arc_num else "MAIN"
    return re.sub(r"[^A-Za-z0-9]+", "_", Path(arc_name).stem)[:12].upper()


class BgiArcExtractor(BaseExtractor):
    """Extractor for BGI / Ethornell games stored in data01*.arc archives."""

    engine_name = "bgi_arc"

    def extract(
        self,
        game_dir: Path,
        work_code: str,
        options: dict[str, Any] | None = None,
    ) -> list[SceneBlock]:
        opts = options or {}
        arc_glob = opts.get("arc_glob", "data01*.arc")
        exclude_arcs = set(opts.get("exclude_arcs", []))

        arc_files = sorted(
            p for p in game_dir.glob(arc_glob) if p.name not in exclude_arcs
        )
        if not arc_files:
            raise FileNotFoundError(f"No BGI arc files matching {arc_glob} in {game_dir}")

        scenes: list[SceneBlock] = []
        scene_idx = 0
        for arc_path in arc_files:
            entries = read_bgi_arc20(arc_path)
            for name, raw_bytes in entries:
                if not raw_bytes.startswith(b"BurikoCompiledScriptVer1.00\x00"):
                    continue
                lname = name.lower()
                if any(skip in lname for skip in ("_sys", "system", "title", "staff", "credit", "omake_sys", "debug")):
                    continue
                scene_idx += 1
                route_code = _infer_bgi_route(work_code, arc_path.name, name)
                block = parse_bgi_script(
                    raw_bytes,
                    work_code=work_code,
                    source_file=f"{arc_path.name}:{name}",
                    scene_index=scene_idx,
                    route_code=route_code,
                )
                if block.lines:
                    scenes.append(block)
        return scenes
