"""Clean PDF-to-Markdown conversion artifacts in knowledge base markdown files."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re

DEFAULT_KB_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base" / "Dokumen knowlage base TEAM DSGA"

_CTRL_ZERO_WIDTH_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u00ad\u200b-\u200f\ufeff]")
_PUA_BULLET_LINE_RE = re.compile(r"^([ \t]*)\uf0b7[ \t]*", re.MULTILINE)
_PUA_ALL_RE = re.compile(r"[\ue000-\uf8ff]")
_BASE64_IMG_RE = re.compile(r"!\[[^\]]*\]\(data:image/[^)]+\)")
_PIC_TEXT_BLOCK_RE = re.compile(r"<!--\s*Start of picture text\s*-->.*?<!--\s*End of picture text\s*-->", re.DOTALL | re.IGNORECASE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_UNWRAP_SIMPLE_TAG_RE = re.compile(r"<(u|mark|sub)\b[^>]*>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
_SUP_TAG_RE = re.compile(r"<sup\b[^>]*>(.*?)</sup>", re.DOTALL | re.IGNORECASE)
_SUP_FOOTNOTE_INNER_RE = re.compile(r"^(?:[0-9,\-\u2013\s]+|[a-c])$", re.IGNORECASE)
_SUP_SCI_PREFIX_RE = re.compile(r"(?:^|[^A-Za-z0-9])(?:[Rr\u03c7xp]|10|cm|km|mm|m)$")
_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_AUTOLINK_RE = re.compile(r"<(https?://[^>\s]+)>")
_PDF_ESCAPE_RE = re.compile(r"\\([\[\]*\-><.= ])")
_EMPTY_EMPH_RE = re.compile(r"\*\*[ \t]*\*\*|__[ \t]*__|(?<!\*)\*[ \t]+\*(?!\*)|(?<!_)_[ \t]+_(?!_)")
_BOLD_PUNCT_GAP_RE = re.compile(r"(?:\*\*|__)[ \t]*([,;:])[ \t]*(?:\*\*|__)")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")
_TOC_DOTS_RE = re.compile(r"\.{5,}|(?:\.\s+){4,}\.")
_PAGE_NUM_DIGITS_RE = re.compile(r"^[-\u2013\u2014|]?\s*\d{1,4}\s*[-\u2013\u2014|]?$")
_PAGE_NUM_LABEL_RE = re.compile(r"^(?:page|hal\.?|halaman)\s*\d+(?:\s*(?:of|dari|/)\s*\d+)?$", re.IGNORECASE)
_PAGE_NUM_ROMAN_RE = re.compile(r"^(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii|xiii|xiv|xv|xvi|xvii|xviii|xix|xx)$", re.IGNORECASE)
_LIST_PREFIX_RE = re.compile(r"^(?:[-*]\s+|\d+[.)]\s+|[a-zA-Z][.)]\s+)")
_RECURRING_LABEL_PREFIX_RE = re.compile(r"^(?:sources?|sumber|tabel|table|gambar|figure|catatan|keterangan)\b\s*:?", re.IGNORECASE)
_RUNNING_CHROME_CUE_RE = re.compile(
    r"issn|doi|\bvol\.?\b|\bvolume\b|\bnomor\b|\bno\.?\s*<n>|\bhal\.?\s*<n>|jurnal|journal|"
    r"https?://|\bnim\.?\b|\bcorona\b|\biicls\b|\bcoping\b|<n>;\s*<n>\(<n>\)\s*:\s*<n>",
    re.IGNORECASE,
)
_INLINE_MULTI_SPACE_RE = re.compile(r"^([ \t]*)(.*)$")


def _unwrap_outer_emphasis(text: str) -> str:
    """Strip matching outer emphasis markers wrapping an entire heading title."""
    s = text.strip()
    while True:
        changed = False
        for marker in ("**_", "_**", "**", "__", "_", "*"):
            end_marker = marker[::-1] if marker in ("**_", "_**") else marker
            if len(s) <= len(marker) + len(end_marker):
                continue
            if s.startswith(marker) and s.endswith(end_marker):
                inner = s[len(marker) : -len(end_marker)]
                if marker not in inner and end_marker not in inner:
                    s = inner.strip()
                    changed = True
                    break
        if not changed:
            break
    return s


def _clean_sup_tags(text: str) -> tuple[str, int]:
    """Drop affiliation/footnote superscripts while keeping scientific exponents intact."""
    count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        raw_inner = match.group(1).strip()
        stripped = re.sub(r"[*_~\s]+", "", raw_inner)
        if not stripped:
            return ""
        prefix = text[max(0, match.start() - 8) : match.start()]
        if len(stripped) <= 10 and _SUP_FOOTNOTE_INNER_RE.fullmatch(stripped):
            if not _SUP_SCI_PREFIX_RE.search(prefix):
                return ""
        return raw_inner

    return _SUP_TAG_RE.sub(_replace, text), count


def _normalize_running_line(line: str) -> str:
    s = re.sub(r"[*_`]", "", line).strip()
    s = re.sub(r"\s+", " ", s).lower()
    return re.sub(r"\b\d+\b", "<n>", s)


def _strip_running_chrome(lines: list[str]) -> tuple[list[str], int]:
    """Detect and strip repeated PDF running headers/footers per document."""
    norm_counts: Counter[str] = Counter()
    heading_norms: set[str] = set()
    first_nonempty_idx: dict[str, int] = {}

    nonempty_seen = 0
    for idx, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        nonempty_seen += 1
        if s.startswith("#"):
            heading_norms.add(_normalize_running_line(s.lstrip("#").strip()))
            continue
        if (s.startswith("|") and s.endswith("|")) or _LIST_PREFIX_RE.match(s) or len(s) > 180:
            continue
        norm = _normalize_running_line(s)
        if _RECURRING_LABEL_PREFIX_RE.match(norm) or norm.endswith(":"):
            continue
        norm_counts[norm] += 1
        first_nonempty_idx.setdefault(norm, nonempty_seen)

    to_remove: set[str] = set()
    cue_matched: set[str] = set()
    for norm, count in norm_counts.items():
        if count >= 3 and _RUNNING_CHROME_CUE_RE.search(norm):
            to_remove.add(norm)
            cue_matched.add(norm)
        elif count >= 5 and len(norm) <= 120 and not (norm.endswith(".") and len(norm) > 60):
            to_remove.add(norm)

    if not to_remove:
        return lines, 0

    kept_title_norms: set[str] = set()
    cleaned_lines: list[str] = []
    removed = 0
    nonempty_seen = 0

    for line in lines:
        s = line.strip()
        if s:
            nonempty_seen += 1
        if (
            s
            and not s.startswith("#")
            and not (s.startswith("|") and s.endswith("|"))
            and not _LIST_PREFIX_RE.match(s)
            and len(s) <= 180
        ):
            norm = _normalize_running_line(s)
            if norm in to_remove:
                keep_first_title = (
                    norm not in cue_matched
                    and norm not in heading_norms
                    and norm not in kept_title_norms
                    and first_nonempty_idx.get(norm, 999) <= 15
                )
                if keep_first_title:
                    kept_title_norms.add(norm)
                    cleaned_lines.append(line)
                else:
                    removed += 1
                continue
        cleaned_lines.append(line)

    return cleaned_lines, removed


def clean_markdown(text: str) -> tuple[str, dict[str, int]]:
    """Remove PDF-to-Markdown artifacts while preserving headings, prose, tables, and lists."""
    stats: Counter[str] = Counter()

    # 1. Line endings, control/zero-width chars, and PDF Wingdings PUA glyphs.
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned, n = _CTRL_ZERO_WIDTH_RE.subn("", cleaned)
    stats["control_chars_removed"] += n
    cleaned, n = _PUA_BULLET_LINE_RE.subn(r"\1- ", cleaned)
    stats["pua_chars_cleaned"] += n
    cleaned = cleaned.replace("\uf0b7", " ")
    cleaned, n = _PUA_ALL_RE.subn("", cleaned)
    stats["pua_chars_cleaned"] += n

    # 2. Embedded base64 images.
    cleaned, n = _BASE64_IMG_RE.subn("", cleaned)
    stats["base64_images_removed"] += n

    # 3. PyMuPDF4LLM picture-text OCR blocks and HTML comments.
    cleaned, n = _PIC_TEXT_BLOCK_RE.subn("", cleaned)
    stats["picture_text_blocks_removed"] += n
    cleaned, n = _HTML_COMMENT_RE.subn("", cleaned)
    stats["picture_text_blocks_removed"] += n

    # 4. HTML tags & autolinks.
    while True:
        cleaned, n = _UNWRAP_SIMPLE_TAG_RE.subn(r"\2", cleaned)
        stats["html_tags_cleaned"] += n
        if n == 0:
            break
    cleaned, n = _clean_sup_tags(cleaned)
    stats["html_tags_cleaned"] += n

    br_fixed_lines: list[str] = []
    for line in cleaned.split("\n"):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            line, n = _BR_TAG_RE.subn(" ", line)
        else:
            line, n = _BR_TAG_RE.subn("\n", line)
        stats["html_tags_cleaned"] += n
        br_fixed_lines.append(line)
    cleaned = "\n".join(br_fixed_lines)

    cleaned, n = _AUTOLINK_RE.subn(r"\1", cleaned)
    stats["html_tags_cleaned"] += n

    # 5. Backslash escapes from PDF converters.
    cleaned, n = _PDF_ESCAPE_RE.subn(r"\1", cleaned)
    stats["escapes_cleaned"] += n

    # 6. Broken emphasis & redundant heading bold wrappers.
    cleaned, n1 = _BOLD_PUNCT_GAP_RE.subn(r"\1 ", cleaned)
    cleaned, n2 = _EMPTY_EMPH_RE.subn("", cleaned)
    stats["emphasis_cleaned"] += n1 + n2

    heading_fixed: list[str] = []
    for line in cleaned.split("\n"):
        m = _HEADING_RE.match(line)
        if m:
            hashes, title = m.group(1), m.group(2)
            unwrapped = _unwrap_outer_emphasis(title)
            if unwrapped != title.strip():
                stats["emphasis_cleaned"] += 1
            heading_fixed.append(f"{hashes} {unwrapped}" if unwrapped else hashes)
        else:
            heading_fixed.append(line)

    # 7 & 8. TOC dot leaders and standalone page numbers.
    filtered_lines: list[str] = []
    for line in heading_fixed:
        s = line.strip()
        if _TOC_DOTS_RE.search(s):
            stats["toc_lines_removed"] += 1
            continue
        is_table = s.startswith("|") and s.endswith("|")
        if not is_table and s:
            unwrapped_s = s.strip("*_ ").strip()
            if (
                _PAGE_NUM_DIGITS_RE.fullmatch(unwrapped_s)
                or _PAGE_NUM_LABEL_RE.fullmatch(unwrapped_s)
                or _PAGE_NUM_ROMAN_RE.fullmatch(unwrapped_s)
            ):
                stats["page_numbers_removed"] += 1
                continue
        filtered_lines.append(line)

    # 9. Repeated PDF running headers and footers.
    filtered_lines, n = _strip_running_chrome(filtered_lines)
    stats["running_chrome_removed"] += n

    # 10. Whitespace normalization.
    ws_lines: list[str] = []
    for line in filtered_lines:
        line = line.rstrip()
        s = line.strip()
        if s and not (s.startswith("|") and s.endswith("|")):
            m = _INLINE_MULTI_SPACE_RE.match(line)
            if m:
                indent, body = m.group(1), m.group(2)
                body = re.sub(r" {2,}", " ", body)
                line = f"{indent}{body}"
        ws_lines.append(line)

    result = "\n".join(ws_lines)
    result = re.sub(r"\n{3,}", "\n\n", result).strip("\n")
    if result:
        result += "\n"
    return result, dict(stats)


def process_directory(input_dir: Path, output_dir: Path | None = None, dry_run: bool = False) -> int:
    """Clean all markdown files under input_dir and print a per-file summary."""
    target_dir = output_dir if output_dir is not None else input_dir
    files = sorted(input_dir.glob("*.md"), key=lambda p: p.name.lower())
    if not files:
        print(f"No .md files found in: {input_dir}")
        return 1

    if not dry_run and output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    total_before = 0
    total_after = 0
    changed_files = 0
    totals: Counter[str] = Counter()

    for path in files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned, stats = clean_markdown(raw)
        before_bytes = len(raw.encode("utf-8"))
        after_bytes = len(cleaned.encode("utf-8"))
        total_before += before_bytes
        total_after += after_bytes
        totals.update(stats)

        dest = target_dir / path.name
        is_changed = cleaned != raw or (output_dir is not None and not dest.exists())
        if is_changed:
            changed_files += 1
            if not dry_run:
                dest.write_text(cleaned, encoding="utf-8", newline="\n")

        pct = ((before_bytes - after_bytes) / before_bytes * 100.0) if before_bytes else 0.0
        flag = "CHANGED" if is_changed else "UNCHANGED"
        print(
            f"[{flag:9s}] {path.name:36s} | {before_bytes:7d} -> {after_bytes:7d} B (-{pct:5.1f}%) | "
            f"img:{stats.get('base64_images_removed', 0)} pic:{stats.get('picture_text_blocks_removed', 0)} "
            f"html:{stats.get('html_tags_cleaned', 0)} toc:{stats.get('toc_lines_removed', 0)} "
            f"pg:{stats.get('page_numbers_removed', 0)} hdr:{stats.get('running_chrome_removed', 0)}"
        )

    mode = "DRY RUN" if dry_run else "CLEANED"
    total_pct = ((total_before - total_after) / total_before * 100.0) if total_before else 0.0
    print(f"\n=== {mode} SUMMARY ===")
    print(f"Files: {len(files)} | Modified: {changed_files}")
    print(f"Total size: {total_before:,} -> {total_after:,} bytes (-{total_pct:.1f}%)")
    print(f"Totals: {dict(totals)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean PDF-to-Markdown artifacts from knowledge base files.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_KB_DIR, help="Source directory of .md files.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output directory (edits in place if omitted).")
    parser.add_argument("--dry-run", action="store_true", help="Report cleaning changes without writing files.")
    args = parser.parse_args()
    return process_directory(args.input_dir, args.output_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
