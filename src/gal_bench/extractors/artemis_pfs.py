"""Artemis Engine (PFS v8 + .ast Lua table) pure-Python extractor.

Supports:
- Sakura no Uta 10th Anniversary (sakuranouta10th.pfs)
- Sakura no Toki (sakuranotoki.pfs + sakuranotoki.pfs.010 patch)
- Tsui no Sora Remake 2025 (tsuinosora_remake2025ver.pfs)
"""

from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path
from typing import Any

from gal_bench.extractors.base import BaseExtractor, SceneBlock, ScriptLine


def read_pfs8_entries(pfs_path: Path) -> tuple[bytes, dict[str, tuple[int, int]]]:
    """Read a PFS v8 ('pf8') archive index and derive its 20-byte SHA-1 XOR key."""
    with pfs_path.open("rb") as fp:
        sig = fp.read(3)
        if sig != b"pf8":
            raise ValueError(f"Unsupported PFS signature {sig!r} in {pfs_path}")
        idx_size = struct.unpack("<I", fp.read(4))[0]
        idx_bytes = fp.read(idx_size)

    key = hashlib.sha1(idx_bytes).digest()
    pos = 0
    count = struct.unpack_from("<I", idx_bytes, pos)[0]
    pos += 4
    entries: dict[str, tuple[int, int]] = {}
    for _ in range(count):
        nlen = struct.unpack_from("<I", idx_bytes, pos)[0]
        pos += 4
        name = idx_bytes[pos : pos + nlen].decode("utf-8", "replace")
        pos += nlen
        pos += 4  # reserved / flags
        offset, size = struct.unpack_from("<II", idx_bytes, pos)
        pos += 8
        entries[name.replace("\\", "/")] = (offset, size)
    return key, entries


def extract_pfs8_file(pfs_path: Path, key: bytes, offset: int, size: int) -> bytes:
    """Read and SHA-1 XOR-decrypt a single file entry from a PFS v8 archive."""
    with pfs_path.open("rb") as fp:
        fp.seek(offset)
        raw = fp.read(size)
    # Fast vectorized-like byte XOR using repeating key
    if not raw:
        return b""
    key_len = len(key)
    out = bytearray(raw)
    for k in range(key_len):
        kb = key[k]
        out[k::key_len] = bytes(b ^ kb for b in out[k::key_len])
    return bytes(out)


# --- Lightweight Lua Table Tokenizer & Recursive Descent Parser for .ast ---

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    |(?P<COMMENT>--[^\n]*)
    |(?P<STRING>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
    |(?P<NUMBER>-?\d+(?:\.\d+)?)
    |(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<SYMBOL>[{}\[\]=,])
    """,
    re.VERBOSE,
)


def _unescape_lua_str(s: str) -> str:
    inner = s[1:-1]
    if "\\" not in inner:
        return inner
    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == "r":
                out.append("\r")
            elif nxt == "t":
                out.append("\t")
            elif nxt in ('"', "'", "\\"):
                out.append(nxt)
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


class _AstLuaParser:
    """Fast recursive-descent parser for Artemis .ast Lua table blocks."""

    def __init__(self, text: str) -> None:
        self.tokens: list[tuple[str, str]] = []
        for m in _TOKEN_RE.finditer(text):
            kind = m.lastgroup
            if kind in ("WS", "COMMENT") or kind is None:
                continue
            self.tokens.append((kind, m.group()))
        self.pos = 0
        self.n = len(self.tokens)

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < self.n else None

    def consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        if expected is not None and tok[1] != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r} at token {self.pos}")
        self.pos += 1
        return tok

    def parse_top_level(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        while self.pos < self.n:
            tok = self.peek()
            if tok is None:
                break
            if tok[0] == "IDENT" and self.pos + 1 < self.n and self.tokens[self.pos + 1][1] == "=":
                key = self.consume()[1]
                self.consume("=")
                result[key] = self.parse_value()
            else:
                self.pos += 1
        return result

    def parse_value(self) -> Any:
        tok = self.peek()
        if tok is None:
            return None
        kind, val = tok
        if kind == "STRING":
            self.pos += 1
            return _unescape_lua_str(val)
        if kind == "NUMBER":
            self.pos += 1
            return float(val) if "." in val else int(val)
        if kind == "IDENT":
            self.pos += 1
            if val == "true":
                return True
            if val == "false":
                return False
            if val == "nil":
                return None
            return val
        if val == "{":
            return self.parse_table()
        self.pos += 1
        return val

    def parse_table(self) -> tuple[list[Any], dict[str, Any]]:
        """Parse a Lua table into (positional_items, named_items)."""
        self.consume("{")
        arr: list[Any] = []
        kv: dict[str, Any] = {}
        while self.pos < self.n:
            tok = self.peek()
            if tok is None or tok[1] == "}":
                if tok is not None:
                    self.consume("}")
                break
            if tok[1] == ",":
                self.consume(",")
                continue
            # [expr] = val
            if tok[1] == "[":
                self.consume("[")
                k = self.parse_value()
                self.consume("]")
                self.consume("=")
                kv[str(k)] = self.parse_value()
            elif (
                tok[0] == "IDENT"
                and self.pos + 1 < self.n
                and self.tokens[self.pos + 1][1] == "="
            ):
                k = self.consume()[1]
                self.consume("=")
                kv[k] = self.parse_value()
            else:
                arr.append(self.parse_value())
        return (arr, kv)


def _extract_speaker_from_name_field(name_val: Any) -> str | None:
    """Extract Japanese speaker name from Artemis block.text.name."""
    if not isinstance(name_val, tuple):
        return str(name_val) if isinstance(name_val, str) else None
    arr, kv = name_val
    ja = kv.get("ja")
    if isinstance(ja, tuple):
        ja_arr, _ = ja
        parts = [str(x) for x in ja_arr if isinstance(x, str) and x.strip()]
        if parts:
            return parts[0].strip()
    if isinstance(ja, str) and ja.strip():
        return ja.strip()
    # Fallback: first string in arr
    for item in arr:
        if isinstance(item, str) and item.strip():
            return item.strip()
    return None


def _extract_voice_from_block(text_kv: dict[str, Any], block_arr: list[Any]) -> str | None:
    vo = text_kv.get("vo")
    if isinstance(vo, tuple):
        vo_arr, _ = vo
        for entry in vo_arr:
            if isinstance(entry, tuple):
                _, ekv = entry
                if "file" in ekv:
                    return str(ekv["file"])
    for cmd in block_arr:
        if isinstance(cmd, tuple):
            carr, ckv = cmd
            if carr and carr[0] == "vo" and "file" in ckv:
                return str(ckv["file"])
    return None


def _render_ja_tokens(ja_table: Any) -> tuple[str, str, list[tuple[str, str]]]:
    """Render Artemis text.ja array into (pure_text, tagged_text, ruby_pairs)."""
    if not isinstance(ja_table, tuple):
        return "", "", []
    outer_arr, _ = ja_table
    pure_parts: list[str] = []
    tagged_parts: list[str] = []
    rubies: list[tuple[str, str]] = []
    pending_ruby: str | None = None

    for seg in outer_arr:
        items = seg[0] if isinstance(seg, tuple) else [seg]
        for item in items:
            if isinstance(item, str):
                if pending_ruby is not None:
                    pure_parts.append(item)
                    tagged_parts.append(f"<ruby base={item!r}>{pending_ruby}</ruby>")
                    rubies.append((item, pending_ruby))
                    pending_ruby = None
                else:
                    pure_parts.append(item)
                    tagged_parts.append(item)
            elif isinstance(item, tuple):
                iarr, ikv = item
                cmd = iarr[0] if iarr else None
                if cmd == "ruby":
                    if "text" in ikv:
                        pending_ruby = str(ikv["text"])
                    else:
                        pending_ruby = None
                elif cmd in ("rt2", "rt"):
                    pure_parts.append("")
                    tagged_parts.append("<rt2/>")
                elif cmd == "exfont":
                    sz = ikv.get("size", "")
                    tagged_parts.append(f"<exfont size={sz}/>")
                elif cmd == "tx":
                    txt = str(ikv.get("text", ""))
                    if txt:
                        pure_parts.append(txt)
                        tagged_parts.append(txt)
    pure = "".join(pure_parts).strip()
    tagged = "".join(tagged_parts).strip()
    return pure, tagged, rubies


def _infer_route_code(work_code: str, stem: str) -> str:
    """Map Artemis script filename stem to a clean, stable route/chapter code."""
    s = stem.lower()
    if work_code == "SNU":
        m = re.match(r"^(\d+)_([a-z0-9]+)", s)
        if m:
            num, tag = m.group(1), m.group(2)
            return f"CH{num}_{tag.upper()[:8]}"
        return s[:12].upper()
    if work_code == "SNT":
        m = re.match(r"^(\d+)_([a-z]+)", s)
        if m:
            num, tag = m.group(1), m.group(2)
            return f"CH{num}_{tag.upper()[:8]}"
        m2 = re.match(r"^(\d+)_", s)
        if m2:
            return f"CH{m2.group(1)}"
        return s[:12].upper()
    return re.sub(r"[^A-Za-z0-9]+", "_", stem)[:14].upper() or "MAIN"


def parse_ast_script(
    ast_text: str,
    work_code: str,
    source_file: str,
    scene_index: int,
) -> SceneBlock:
    """Parse one UTF-8 Artemis .ast file into a SceneBlock."""
    parser = _AstLuaParser(ast_text)
    top = parser.parse_top_level()
    ast_tbl = top.get("ast")
    stem = Path(source_file).stem
    route_code = _infer_route_code(work_code, stem)
    scene_id = f"S{scene_index:03d}"

    lines: list[ScriptLine] = []
    title = stem
    line_no = 0

    if isinstance(ast_tbl, tuple):
        ast_arr, ast_kv = ast_tbl
        # Blocks can live either as named block_00000.. or positional entries
        ordered_blocks: list[tuple[str, Any]] = []
        for idx, b in enumerate(ast_arr):
            ordered_blocks.append((f"pos_{idx:05d}", b))
        for k in sorted(ast_kv.keys()):
            if k.startswith("block_"):
                ordered_blocks.append((k, ast_kv[k]))

        for _, blk in ordered_blocks:
            if not isinstance(blk, tuple):
                continue
            barr, bkv = blk
            stage_tags: list[str] = []
            for cmd in barr:
                if not isinstance(cmd, tuple):
                    continue
                carr, ckv = cmd
                if not carr:
                    continue
                cname = carr[0]
                if cname == "savetitle" and "text" in ckv and title == stem:
                    title = str(ckv["text"])
                elif cname == "bg" and "file" in ckv:
                    stage_tags.append(f"<bg={ckv['file']}>")
                elif cname == "fg" and "ch" in ckv:
                    stage_tags.append(f"<fg={ckv['ch']}>")
                elif cname == "bgm" and "file" in ckv:
                    stage_tags.append(f"<bgm={ckv['file']}>")

            # Choices (select)
            if "select" in bkv and isinstance(bkv["select"], tuple):
                _, skv = bkv["select"]
                sja = skv.get("ja")
                if isinstance(sja, tuple):
                    for opt in sja[0]:
                        opt_txt = ""
                        if isinstance(opt, tuple) and opt[0]:
                            opt_txt = "".join(str(x) for x in opt[0] if isinstance(x, str))
                        elif isinstance(opt, str):
                            opt_txt = opt
                        if opt_txt.strip():
                            line_no += 1
                            lines.append(
                                ScriptLine(
                                    line_no=line_no,
                                    speaker="CHOICE",
                                    text_pure=f"[選択肢] {opt_txt.strip()}",
                                    text_tagged=f"<select>{opt_txt.strip()}</select>",
                                    is_choice=True,
                                )
                            )

            # Dialogue / narration block
            text_tbl = bkv.get("text")
            if isinstance(text_tbl, tuple):
                _, tkv = text_tbl
                ja_tbl = tkv.get("ja")
                if ja_tbl is None:
                    continue
                pure, tagged, rubies = _render_ja_tokens(ja_tbl)
                if not pure:
                    continue
                speaker = _extract_speaker_from_name_field(tkv.get("name"))
                voice_id = _extract_voice_from_block(tkv, barr)
                prefix_tags = list(stage_tags)
                if voice_id:
                    prefix_tags.append(f"<vo={voice_id}>")
                tagged_full = "".join(prefix_tags) + tagged
                line_no += 1
                lines.append(
                    ScriptLine(
                        line_no=line_no,
                        speaker=speaker,
                        text_pure=pure,
                        text_tagged=tagged_full,
                        voice_id=voice_id,
                        ruby_pairs=rubies,
                        raw_tags=prefix_tags,
                    )
                )

    return SceneBlock(
        work_code=work_code,
        scene_id=scene_id,
        route_code=route_code,
        title=title,
        source_file=source_file,
        lines=lines,
        metadata={"stem": stem},
    )


class ArtemisPfsExtractor(BaseExtractor):
    """Extractor for Artemis Engine games packaged in .pfs archives."""

    engine_name = "artemis_pfs"

    def extract(
        self,
        game_dir: Path,
        work_code: str,
        options: dict[str, Any] | None = None,
    ) -> list[SceneBlock]:
        opts = options or {}
        pfs_names: list[str] = opts.get("pfs_files", [])
        if not pfs_names:
            raise ValueError("ArtemisPfsExtractor requires options['pfs_files']")

        # Layer archives in order so patch archives (.pfs.010) override base scripts
        merged_sources: dict[str, tuple[Path, bytes, int, int]] = {}
        for pfs_name in pfs_names:
            pfs_path = game_dir / pfs_name
            if not pfs_path.exists():
                raise FileNotFoundError(f"Missing PFS archive: {pfs_path}")
            key, entries = read_pfs8_entries(pfs_path)
            for name, (off, sz) in entries.items():
                if name.lower().startswith("script/") and name.lower().endswith(".ast"):
                    merged_sources[name] = (pfs_path, key, off, sz)

        # Deterministic sort by script path (numeric-aware)
        def _nat_key(name: str) -> list[Any]:
            return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]

        sorted_names = sorted(merged_sources.keys(), key=_nat_key)
        scenes: list[SceneBlock] = []
        scene_idx = 0
        for name in sorted_names:
            stem_lower = Path(name).stem.lower()
            # Skip non-story engine utility scripts
            if stem_lower in ("brandlogo", "gamestart", "pack", "title", "staffroll", "debug"):
                continue
            pfs_path, key, off, sz = merged_sources[name]
            raw_bytes = extract_pfs8_file(pfs_path, key, off, sz)
            text = raw_bytes.decode("utf-8", errors="replace")
            scene_idx += 1
            block = parse_ast_script(text, work_code=work_code, source_file=name, scene_index=scene_idx)
            if block.lines:
                scenes.append(block)
        return scenes
