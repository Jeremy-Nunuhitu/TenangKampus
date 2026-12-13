"""Structure-aware Markdown and table chunker for the TenangKampus knowledge base."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_KB_DIR = DATA_DIR / "knowledge_base"
DEFAULT_OUTPUT_PATH = DATA_DIR / "kb_chunks.jsonl"

# Explicit document metadata keyed by lowercase filename.
FILE_META: dict[str, dict] = {
    "stres_mahasiswa.md": {
        "doc_type": "guide",
        "language": "id",
        "topics_id": ["stres akademik", "burnout", "tanda stres", "skrining awal", "bantuan profesional"],
    },
    "teknik_relaksasi.md": {
        "doc_type": "guide",
        "language": "id",
        "topics_id": [
            "teknik relaksasi",
            "pernapasan kotak",
            "box breathing",
            "pernapasan 4-7-8",
            "grounding",
            "relaksasi otot progresif",
            "journaling",
            "regulasi emosi",
        ],
    },
    "manajemen_tidur_waktu.md": {
        "doc_type": "guide",
        "language": "id",
        "topics_id": [
            "sleep hygiene",
            "kebersihan tidur",
            "susah tidur",
            "insomnia",
            "manajemen waktu",
            "prokrastinasi",
            "pomodoro",
            "burnout",
        ],
    },
    "buku_keperawatan_jiwa.md": {
        "doc_type": "book",
        "language": "id",
        "topics_id": [
            "keperawatan jiwa",
            "kesehatan jiwa",
            "stres",
            "kecemasan",
            "depresi",
            "koping",
            "manajemen krisis",
            "terapi keperawatan",
        ],
    },
    "tidur_mental_maba.md": {
        "doc_type": "thesis",
        "language": "id",
        "topics_id": ["kualitas tidur", "kesehatan mental", "mahasiswa baru", "psqi", "susah tidur"],
    },
    "dass42.md": {
        "doc_type": "instrument",
        "language": "en",
        "topics_id": [
            "dass-42",
            "kuesioner depresi kecemasan stres",
            "skala penilaian stres",
            "skrining psikologis",
        ],
    },
    "69782-253891-1-pb.md": {
        "doc_type": "journal",
        "language": "en",
        "topics_id": [
            "srq-20",
            "validasi srq-20 indonesia",
            "skrining kesehatan mental",
            "mahasiswa indonesia",
            "prasetio",
            "faktor gejala",
        ],
    },
    "burnout_kualitas_hidup.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["burnout", "kualitas hidup", "mahasiswa kedokteran", "kelelahan akademik"],
    },
    "burnout_performa_akademik.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["burnout", "performa akademik", "kelelahan emosional", "mahasiswa kedokteran"],
    },
    "cegah_stigma_bunuh_diri.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["stigma", "kesehatan mental mahasiswa", "pencegahan bunuh diri", "dukungan sosial"],
    },
    "coping_stres_yogya.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["strategi koping", "coping stres", "stres akademik", "mahasiswa yogyakarta"],
    },
    "dampak_stres_skripsi.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["stres skripsi", "tugas akhir", "stres akademik", "dampak psikologis"],
    },
    "deep_breathing_kecemasan.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["deep breathing", "pernapasan dalam", "relaksasi napas", "kecemasan", "stres"],
    },
    "fenomena_stres_akademik.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["stres akademik", "beban kuliah", "mahasiswa", "tekanan belajar"],
    },
    "meta_stress_sleep_urban.md": {
        "doc_type": "journal",
        "language": "en",
        "topics_id": ["stres", "kualitas tidur", "mahasiswa perkotaan", "meta analisis", "insomnia"],
    },
    "pss10_indonesia.md": {
        "doc_type": "journal",
        "language": "en",
        "topics_id": ["pss-10", "perceived stress scale", "pengukuran stres", "mahasiswa indonesia"],
    },
    "relaksasi_benson_stres.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["relaksasi benson", "pernapasan dalam", "mengatasi stres", "teknik relaksasi"],
    },
    "stres_akademik_maba.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["stres akademik", "mahasiswa baru", "adaptasi kuliah", "tekanan akademik"],
    },
    "stress_sleep_adolescents.md": {
        "doc_type": "journal",
        "language": "en",
        "topics_id": ["stres", "kualitas tidur", "remaja", "kecemasan", "depresi", "gangguan tidur"],
    },
    "stress_sleep_nursing.md": {
        "doc_type": "journal",
        "language": "en",
        "topics_id": ["stres", "kualitas tidur", "mahasiswa keperawatan", "beban akademik"],
    },
    "tantangan_kesehatan_mental.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["kesehatan mental mahasiswa", "tantangan psikologis", "stres kuliah", "layanan konseling"],
    },
    "test_anxiety_coping_uae.md": {
        "doc_type": "journal",
        "language": "en",
        "topics_id": ["kecemasan ujian", "test anxiety", "strategi koping", "coping mahasiswa"],
    },
    "test_anxiety_math.md": {
        "doc_type": "journal",
        "language": "en",
        "topics_id": ["kecemasan ujian", "kecemasan matematika", "test anxiety", "stres belajar"],
    },
    "tidur_mental_kedokteran.md": {
        "doc_type": "journal",
        "language": "id",
        "topics_id": ["kualitas tidur", "kesehatan mental", "mahasiswa kedokteran", "gangguan tidur"],
    },
    "time_management_stress.md": {
        "doc_type": "journal",
        "language": "en",
        "topics_id": ["manajemen waktu", "stres akademik", "prokrastinasi", "mengatur jadwal kuliah"],
    },
}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_URL_ANCHOR_RE = re.compile(r"\s*\[URL[^\]]*\]\(#page-\d+\)")
_REF_HEADING_RE = re.compile(
    r"^(?:daftar\s+pustaka|daftar\s+referensi|daftar\s+rujukan|referensi|references|bibliography)\b",
    re.IGNORECASE,
)
_ADMIN_HEADING_RE = re.compile(
    r"^(?:halaman\s+judul|halaman\s+persetujuan|lembar\s+pengesahan|surat\s+pernyataan|"
    r"lembar\s+persembahan|motto|kata\s+pengantar|daftar\s+isi|daftar\s+tabel|daftar\s+gambar|"
    r"redaksi|all\s+right\s+reserved|skripsi|program\s+studi|fakultas\s+psikologi)\b",
    re.IGNORECASE,
)
_AUTHOR_BIO_HEADING_RE = re.compile(
    r"^(?:tentang\s+penulis|biodata\s+penulis|riwayat\s+hidup\s+penulis)\b",
    re.IGNORECASE,
)
_MAJOR_CONTENT_RE = re.compile(
    r"^(?:abstrak|abstract|bab\b|lampiran\b|pendahuluan\b|kajian\s+pustaka\b|metode\b|hasil\b|penutup\b)",
    re.IGNORECASE,
)
_TABLE_SEP_RE = re.compile(r"^\|[\s:\-|]+\|$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ID_STOPWORDS = re.compile(r"\b(?:yang|dan|pada|dengan|untuk|dari|dalam|tidak|atau|adalah)\b", re.IGNORECASE)


def _scan_root(kb_dir: Path) -> Path:
    resolved = kb_dir.resolve()
    if Path(".").resolve().drive and not str(resolved).startswith("\\\\?\\"):
        return Path(f"\\\\?\\{resolved}")
    return resolved


def _infer_meta(filename: str, text: str) -> dict:
    meta = FILE_META.get(filename.lower())
    if meta is not None:
        return dict(meta)
    sample = text[:5000]
    id_hits = len(_ID_STOPWORDS.findall(sample))
    return {
        "doc_type": "journal",
        "language": "id" if id_hits >= 15 else "en",
        "topics_id": [],
    }


def _clean_heading_title(raw_title: str) -> str:
    cleaned = _URL_ANCHOR_RE.sub("", raw_title).strip()
    cleaned = re.sub(r"^[^A-Za-z0-9\u0600-\u06FF]+", "", cleaned).strip()
    return cleaned or raw_title.strip()


def _parse_sections(text: str, doc_type: str) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Split markdown into (section_path, body_text) pairs while filtering refs and admin pages."""
    lines = _URL_ANCHOR_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n")).splitlines()
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    skip_until_level: int | None = None
    stats: Counter[str] = Counter()

    def _flush() -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        buf = []
        if not body:
            return
        section_path = " > ".join(title for _, title in stack) if stack else "Ringkasan"
        sections.append((section_path, body))

    for line in lines:
        m = _HEADING_RE.match(line.strip())
        if not m:
            if skip_until_level is None:
                buf.append(line)
            continue

        level = len(m.group(1))
        raw_title = m.group(2).strip()
        norm_title = _clean_heading_title(raw_title)

        # Standalone "BAB" headings precede "# <Chapter Title>" in buku_keperawatan_jiwa.md.
        if re.sub(r"[^a-z]", "", norm_title.lower()) == "bab":
            if skip_until_level is not None and level <= skip_until_level:
                skip_until_level = None
            _flush()
            continue

        if skip_until_level is not None:
            if level <= skip_until_level or _MAJOR_CONTENT_RE.match(norm_title):
                skip_until_level = None
            else:
                continue

        _flush()
        if _REF_HEADING_RE.match(norm_title):
            skip_until_level = level
            stats["skipped_ref_sections"] += 1
            continue

        if doc_type in ("book", "thesis"):
            if _AUTHOR_BIO_HEADING_RE.match(norm_title):
                skip_until_level = min(level, 2)
                stats["skipped_admin_sections"] += 1
                continue
            if _ADMIN_HEADING_RE.match(norm_title):
                skip_until_level = level
                stats["skipped_admin_sections"] += 1
                continue
            if re.match(r"^(?:abstrak|abstract|bab\b|lampiran\b)", norm_title, re.IGNORECASE):
                stack.clear()

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, norm_title))

    if skip_until_level is None:
        _flush()
    return sections, dict(stats)


def _split_blocks(body: str) -> list[tuple[bool, list[str]]]:
    """Group consecutive Markdown table lines vs prose/list lines."""
    blocks: list[tuple[bool, list[str]]] = []
    cur_lines: list[str] = []
    cur_is_table: bool | None = None

    def _push() -> None:
        nonlocal cur_lines, cur_is_table
        if not cur_lines:
            return
        if cur_is_table and len(cur_lines) < 2:
            # A single pipe-wrapped line is not a full table; treat as prose.
            blocks.append((False, cur_lines))
        else:
            blocks.append((bool(cur_is_table), cur_lines))
        cur_lines = []
        cur_is_table = None

    for line in body.split("\n"):
        s = line.strip()
        is_tbl_line = s.startswith("|") and s.endswith("|") and len(s) >= 2
        if cur_is_table is None:
            cur_is_table = is_tbl_line
            cur_lines.append(line)
        elif is_tbl_line == cur_is_table:
            cur_lines.append(line)
        else:
            _push()
            cur_is_table = is_tbl_line
            cur_lines.append(line)
    _push()

    # Merge adjacent non-table blocks separated only by single-line demotion.
    merged: list[tuple[bool, list[str]]] = []
    for is_tbl, lines in blocks:
        if not is_tbl and merged and not merged[-1][0]:
            merged[-1][1].extend(lines)
        else:
            merged.append((is_tbl, lines))
    return merged


def _tail_overlap(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return text
    snippet = text[-overlap:]
    space_idx = snippet.find(" ")
    if 0 <= space_idx < len(snippet) - 20:
        return snippet[space_idx + 1 :].lstrip()
    return snippet.lstrip()


def _split_oversized_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Recursively split a long paragraph by newline, sentence, then space."""
    if len(text) <= max_chars:
        return [text]

    parts = [p.strip() for p in text.split("\n") if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    if len(parts) <= 1:
        words = text.split()
        out: list[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip() if cur else w
            if len(cand) <= max_chars or not cur:
                cur = cand
            else:
                out.append(cur)
                tail = _tail_overlap(cur, overlap)
                cur = f"{tail} {w}".strip() if tail and len(tail) + len(w) + 1 <= max_chars else w
        if cur:
            out.append(cur)
        return out

    chunks: list[str] = []
    cur = ""
    for part in parts:
        if len(part) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(_split_oversized_text(part, max_chars, overlap))
            continue
        sep = "\n" if "\n" in text and "\n" not in part else " "
        cand = f"{cur}{sep}{part}".strip() if cur else part
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            chunks.append(cur)
            tail = _tail_overlap(cur, overlap)
            if tail and len(tail) + len(part) + 1 <= max_chars:
                cur = f"{tail} {part}".strip()
            else:
                cur = part
    if cur:
        chunks.append(cur)
    return chunks


def _chunk_prose_lines(lines: list[str], max_body: int, overlap: int) -> list[str]:
    text = "\n".join(lines).strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur = ""

    for para in paragraphs:
        if len(para) > max_body:
            if cur:
                chunks.append(cur)
                cur = ""
            sub_chunks = _split_oversized_text(para, max_body, overlap)
            chunks.extend(sub_chunks)
            continue

        cand = f"{cur}\n\n{para}" if cur else para
        if len(cand) <= max_body or not cur:
            cur = cand
        else:
            chunks.append(cur)
            tail = _tail_overlap(cur, overlap)
            if tail and len(tail) + len(para) + 2 <= max_body:
                cur = f"{tail}\n\n{para}"
            else:
                cur = para

    if cur:
        chunks.append(cur)
    return chunks


def _compact_table_row(row: str) -> str:
    parts = [re.sub(r" {2,}", " ", cell.strip()) for cell in row.strip().strip("|").split("|")]
    if all(re.fullmatch(r":?-{1,}:?", p or "-") for p in parts):
        parts = [
            ("---:" if p.endswith(":") and not p.startswith(":") else (":---:" if p.startswith(":") and p.endswith(":") else (":---" if p.startswith(":") else "---")))
            for p in parts
        ]
    return "| " + " | ".join(parts) + " |"


def _chunk_table_lines(lines: list[str], max_body: int) -> list[str]:
    rows = [_compact_table_row(l) for l in lines if l.strip()]
    if not rows:
        return []
    header_end = 2 if len(rows) >= 2 and _TABLE_SEP_RE.fullmatch(rows[1]) else 1
    for i in range(header_end, min(len(rows), 5)):
        low = rows[i].lower()
        if "rating scale is as follows" in low or "reminder of rating scale" in low:
            header_end = i + 1

    header = rows[:header_end]
    data_rows = rows[header_end:]
    if not data_rows:
        return ["\n".join(header)]

    header_str = "\n".join(header)
    chunks: list[str] = []
    cur_rows: list[str] = []

    for row in data_rows:
        cand_rows = [*cur_rows, row]
        cand_text = f"{header_str}\n" + "\n".join(cand_rows)
        if len(cand_text) <= max_body or not cur_rows:
            cur_rows = cand_rows
        else:
            chunks.append(f"{header_str}\n" + "\n".join(cur_rows))
            cur_rows = [row]

    if cur_rows:
        chunks.append(f"{header_str}\n" + "\n".join(cur_rows))
    return chunks


def chunk_document(
    text: str,
    source_file: str,
    rel_path: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    min_chars: int = 100,
) -> tuple[list[dict], dict[str, int]]:
    """Chunk a single cleaned markdown document into metadata-rich records."""
    meta = _infer_meta(source_file, text)
    doc_type = meta["doc_type"]
    sections, parse_stats = _parse_sections(text, doc_type=doc_type)

    raw_chunks: list[dict] = []
    effective_min = 60 if doc_type == "guide" else min_chars

    for section_path, body in sections:
        prefix = f"[Sumber: {source_file} | Bagian: {section_path}]\n"
        max_body = max(250, chunk_size - len(prefix))

        for is_table, block_lines in _split_blocks(body):
            if is_table:
                bodies = _chunk_table_lines(block_lines, max_body=max_body)
            else:
                bodies = _chunk_prose_lines(block_lines, max_body=max_body, overlap=chunk_overlap)

            for chunk_body in bodies:
                clean_body = chunk_body.strip()
                if len(clean_body) < effective_min:
                    parse_stats["skipped_short_chunks"] = parse_stats.get("skipped_short_chunks", 0) + 1
                    continue
                content = f"{prefix}{clean_body}"
                raw_chunks.append(
                    {
                        "source_file": source_file,
                        "rel_path": rel_path,
                        "doc_type": doc_type,
                        "language": meta["language"],
                        "section_path": section_path,
                        "topics_id": meta["topics_id"],
                        "is_table": is_table,
                        "char_len": len(content),
                        "content": content,
                    }
                )

    stem = Path(source_file).stem.lower()
    records: list[dict] = []
    for idx, rec in enumerate(raw_chunks):
        records.append({"chunk_id": f"{stem}__{idx:04d}", **rec})
    return records, parse_stats


def chunk_directory(
    kb_dir: Path = DEFAULT_KB_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    min_chars: int = 100,
    dry_run: bool = False,
) -> int:
    """Chunk all .md files under kb_dir and write records as JSONL."""
    if not kb_dir.exists():
        print(f"Knowledge base directory not found: {kb_dir}")
        return 1

    scan_root = _scan_root(kb_dir)
    files = sorted(scan_root.rglob("*.md"), key=lambda p: p.relative_to(scan_root).as_posix().lower())
    if not files:
        print(f"No .md files found in: {kb_dir}")
        return 1

    all_records: list[dict] = []
    total_stats: Counter[str] = Counter()

    for path in files:
        rel_path = path.relative_to(scan_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        recs, stats = chunk_document(
            text=text,
            source_file=path.name,
            rel_path=rel_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chars=min_chars,
        )
        all_records.extend(recs)
        total_stats.update(stats)

        lengths = [r["char_len"] for r in recs]
        tbl_cnt = sum(1 for r in recs if r["is_table"])
        med = int(statistics.median(lengths)) if lengths else 0
        mx = max(lengths) if lengths else 0
        mn = min(lengths) if lengths else 0
        print(
            f"{path.name:34s} | chunks:{len(recs):4d} (tbl:{tbl_cnt:3d}) | "
            f"len[min/med/max]: {mn:3d}/{med:3d}/{mx:4d} | "
            f"skip(ref:{stats.get('skipped_ref_sections', 0):2d}, "
            f"adm:{stats.get('skipped_admin_sections', 0):2d}, "
            f"short:{stats.get('skipped_short_chunks', 0):2d})"
        )

    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in all_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    all_lengths = [r["char_len"] for r in all_records]
    mode = "DRY RUN" if dry_run else "WRITTEN"
    print(f"\n=== CHUNKING {mode} SUMMARY ===")
    print(f"Files: {len(files)} | Total chunks: {len(all_records)} | Table chunks: {sum(1 for r in all_records if r['is_table'])}")
    if all_lengths:
        print(
            f"Char length min={min(all_lengths)}, median={int(statistics.median(all_lengths))}, "
            f"mean={int(statistics.mean(all_lengths))}, max={max(all_lengths)}"
        )
    print(f"Skipped totals: {dict(total_stats)}")
    if not dry_run:
        print(f"Output JSONL: {output_path} ({output_path.stat().st_size:,} bytes)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk TenangKampus markdown knowledge base into JSONL.")
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR, help="Root directory containing .md files.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Destination JSONL file.")
    parser.add_argument("--chunk-size", type=int, default=900, help="Target max characters per chunk.")
    parser.add_argument("--chunk-overlap", type=int, default=150, help="Overlap characters between prose chunks.")
    parser.add_argument("--min-chars", type=int, default=100, help="Minimum raw body length to keep a chunk.")
    parser.add_argument("--dry-run", action="store_true", help="Report chunk stats without writing output file.")
    args = parser.parse_args()
    return chunk_directory(
        kb_dir=args.kb_dir,
        output_path=args.output,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        min_chars=args.min_chars,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
