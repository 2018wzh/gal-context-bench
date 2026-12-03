"""Leaf / Aquaplus (KCAP + LZSS + WA2 .txt script) pure-Python extractor.

Supports:
- WHITE ALBUM2 (IC + CC + CODA unified script.pak, original Japanese)
"""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any

from gal_bench.extractors.base import BaseExtractor, SceneBlock, ScriptLine


def decompress_leaf_lzss(data: bytes) -> bytes:
    """Decompress a Leaf/Aquaplus KCAP LZSS block (8-byte header + 4KB ring buffer)."""
    if len(data) < 8:
        return data
    comp_size, decomp_size = struct.unpack_from("<II", data, 0)
    src = data[8:comp_size] if comp_size <= len(data) else data[8:]
    src_len = len(src)

    ring = bytearray(4096)
    r = 0xFEE
    out = bytearray(decomp_size)
    dst = 0
    pos = 0

    while pos < src_len and dst < decomp_size:
        flags = src[pos]
        pos += 1
        for bit in range(8):
            if pos >= src_len or dst >= decomp_size:
                break
            if flags & (1 << bit):
                b = src[pos]
                pos += 1
                out[dst] = b
                dst += 1
                ring[r] = b
                r = (r + 1) & 0xFFF
            else:
                if pos + 1 >= src_len:
                    break
                b0 = src[pos]
                b1 = src[pos + 1]
                pos += 2
                ref = b0 | ((b1 & 0xF0) << 4)
                length = (b1 & 0x0F) + 3
                for _ in range(length):
                    if dst >= decomp_size:
                        break
                    b = ring[ref]
                    ref = (ref + 1) & 0xFFF
                    out[dst] = b
                    dst += 1
                    ring[r] = b
                    r = (r + 1) & 0xFFF

    return bytes(out[:dst])


def read_kcap_entries(pak_path: Path) -> list[tuple[str, int, bytes]]:
    """Read entries from a Leaf KCAP archive, decompressing flag==1 blocks."""
    with pak_path.open("rb") as fp:
        sig = fp.read(4)
        if sig != b"KCAP":
            raise ValueError(f"Unsupported KCAP signature {sig!r} in {pak_path}")
        _, _, count = struct.unpack("<III", fp.read(12))
        meta: list[tuple[str, int, int, int]] = []
        for _ in range(count):
            rec = fp.read(44)
            flag = struct.unpack_from("<I", rec, 0)[0]
            name = rec[4:28].split(b"\x00", 1)[0].decode("cp932", "replace")
            offset, size = struct.unpack_from("<II", rec, 36)
            meta.append((name, flag, offset, size))

        results: list[tuple[str, int, bytes]] = []
        for name, flag, offset, size in meta:
            fp.seek(offset)
            raw = fp.read(size)
            if flag == 1:
                raw = decompress_leaf_lzss(raw)
            results.append((name, flag, raw))
        return results


_WA2_JP_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff「」『』]")
_WA2_RUBY_RE = re.compile(r"<R([^|>]+)\|([^>]+)>")
_WA2_CTRL_TAG_RE = re.compile(r"\\[a-zA-Z0-9_]+|<[^>]+>")


def _infer_wa2_route(stem: str) -> str:
    """Map WHITE ALBUM2 script numeric ID to IC / CC / CODA route code."""
    s = stem.upper()
    if re.match(r"^1\d{3}", s):
        return "IC"
    if re.match(r"^20\d{2}", s):
        return "CC_COMMON"
    if re.match(r"^21\d{2}", s):
        return "CC_KOHARU"
    if re.match(r"^22\d{2}", s):
        return "CC_CHIAKI"
    if re.match(r"^23\d{2}", s):
        return "CC_MARI"
    if re.match(r"^24\d{2}", s):
        return "CC_SETSUNA"
    if re.match(r"^30\d{2}", s):
        return "CODA_COMMON"
    if re.match(r"^31\d{2}", s):
        return "CODA_KAZUSA"
    if re.match(r"^32\d{2}", s):
        return "CODA_SETSUNA"
    if re.match(r"^33\d{2}", s):
        return "CODA_CHEAT"
    return "EXTRA"


def _is_wa2_speaker_token(tok: str) -> bool:
    """Identify standalone speaker name tokens in WA2 comma-separated stream."""
    if not tok or len(tok) > 16:
        return False
    if tok.startswith(("「", "『", "（", "…", "―", "・", "※")):
        return False
    if any(ch in tok for ch in "。、！？「」『』\\"):
        return False
    return bool(_WA2_JP_RE.search(tok) or tok in ("？？？", "???"))


def _clean_wa2_dialogue(raw_tok: str) -> tuple[str, str, list[tuple[str, str]]]:
    rubies: list[tuple[str, str]] = []
    tagged = raw_tok.strip()

    def _sub_ruby(m: re.Match[str]) -> str:
        base, reading = m.group(1), m.group(2)
        rubies.append((base, reading))
        return base

    pure = _WA2_RUBY_RE.sub(_sub_ruby, tagged)
    pure = pure.replace("\\n", "").replace("\\k", "")
    pure = _WA2_CTRL_TAG_RE.sub("", pure).strip()
    return pure, tagged, rubies


def _parse_wa2_txt_script(
    text: str,
    work_code: str,
    source_file: str,
    scene_index: int,
) -> SceneBlock:
    """Parse a decompressed WA2 comma-separated .txt script into ScriptLines."""
    stem = Path(source_file.split(":")[-1]).stem
    route_code = _infer_wa2_route(stem)
    lines: list[ScriptLine] = []
    line_no = 0
    pending_speaker: str | None = None
    pending_cmds: list[str] = []

    tokens = text.replace("\r\n", "").replace("\n", "").split(",")
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i].strip()
        i += 1
        if not tok:
            continue

        # Pure ASCII / engine command token (e.g. mv01, sepia.AMP, BGM01, etc.)
        if not _WA2_JP_RE.search(tok) and tok != "???":
            pending_cmds.append(tok)
            continue

        # Lookahead: if this token is a short speaker name followed by quoted dialogue
        if (
            _is_wa2_speaker_token(tok)
            and i < n
            and tokens[i].strip().startswith(("「", "『", "（"))
        ):
            pending_speaker = tok
            continue

        pure, tagged, rubies = _clean_wa2_dialogue(tok)
        if not pure:
            continue

        cmd_tags = [f"<cmd={c}>" for c in pending_cmds[-3:]]
        tagged_full = "".join(cmd_tags) + tagged
        line_no += 1
        lines.append(
            ScriptLine(
                line_no=line_no,
                speaker=pending_speaker,
                text_pure=pure,
                text_tagged=tagged_full,
                ruby_pairs=rubies,
                raw_tags=cmd_tags,
            )
        )
        pending_speaker = None
        pending_cmds.clear()

    return SceneBlock(
        work_code=work_code,
        scene_id=f"S{scene_index:03d}",
        route_code=route_code,
        title=stem,
        source_file=source_file,
        lines=lines,
    )


class LeafKcapExtractor(BaseExtractor):
    """Extractor for WHITE ALBUM2 original Japanese KCAP script.pak."""

    engine_name = "leaf_kcap"

    def extract(
        self,
        game_dir: Path,
        work_code: str,
        options: dict[str, Any] | None = None,
    ) -> list[SceneBlock]:
        opts = options or {}
        pak_name = opts.get("pak_file", "script.pak")
        pak_path = game_dir / pak_name
        if not pak_path.exists():
            raise FileNotFoundError(f"Missing KCAP archive: {pak_path}")

        entries = read_kcap_entries(pak_path)

        # Filter to numeric scenario .txt files (1xxx=IC, 2xxx=CC, 3xxx=CODA) in canonical order
        scenario_entries = [
            (name, raw)
            for name, _, raw in entries
            if name.lower().endswith(".txt") and re.match(r"^[123]\d{3}", Path(name).stem)
        ]

        def _wa2_sort_key(item: tuple[str, bytes]) -> tuple[int, str]:
            stem = Path(item[0]).stem
            m = re.match(r"^(\d+)", stem)
            return (int(m.group(1)) if m else 99999, stem.lower())

        scenario_entries.sort(key=_wa2_sort_key)

        scenes: list[SceneBlock] = []
        for idx, (name, raw) in enumerate(scenario_entries, start=1):
            text = raw.decode("cp932", errors="replace")
            block = _parse_wa2_txt_script(
                text,
                work_code=work_code,
                source_file=f"{pak_name}:{name}",
                scene_index=idx,
            )
            if block.lines:
                scenes.append(block)
        return scenes
