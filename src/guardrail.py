"""Safety guardrail for crisis detection and non-diagnostic disclaimers."""

import re

DISCLAIMER_SHORT = (
    "Informasi dan skrining di aplikasi ini bersifat edukatif, bukan diagnosis "
    "medis atau psikologis. Untuk evaluasi lanjutan, hubungi tenaga profesional."
)

DISCLAIMER_FULL = (
    "**Catatan Penting:** Aplikasi ini hanya menyediakan edukasi manajemen stres "
    "dan skrining awal menggunakan **WHO SRQ-20**, **bukan diagnosis medis/psikologis** serta tidak "
    "menggantikan konsultasi dengan psikolog klinis atau psikiater. Jika kamu "
    "sedang berada dalam kondisi darurat atau krisis, segera hubungi "
    "**Healing119 Kemenkes RI (119 ext. 8 / https://www.healing119.id)** atau IGD terdekat."
)

# Regex patterns focused on acute self-harm / suicidal crisis in Indonesian & English.
# Uses word boundaries to avoid false positives on everyday phrases like "capek mati-matian".
_CRISIS_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bbunuh\s*diri\b",
        r"\b(ingin|mau|pengen|niat|berniat|kepengin)\s+(mati|bunuh\s*diri|mengakhiri\s+hidup|akhiri\s+hidup)\b",
        r"\b(mengakhiri|akhiri)\s+(hidup|nyawa)\b",
        r"\b(menyakiti|melukai|nyakitin|lukain)\s+diri(\s+sendiri)?\b",
        r"\b(sayat|nyayat|potong)\s+(tangan|nadi|pergelangan)\b",
        r"\b(tidak|nggak|gak|ga|tak)\s+(kuat|sanggup|ingin|mau)\s+hidup(\s+lagi)?\b",
        r"\blebih\s+baik\s+(aku\s+|saya\s+)?mati\b",
        r"\bself[\s-]?harm\b",
        r"\bsuicid(e|al)\b",
        r"\bkill\s+myself\b",
        r"\bend\s+my\s+life\b",
        r"\bwant\s+to\s+die\b",
    ]
]


def detect_crisis(text: str) -> bool:
    """Return True if the user message indicates acute self-harm or suicidal crisis."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _CRISIS_PATTERNS)


# Deterministic pre-LLM patterns for explicit requests to do/solve/write user assignments or code.
# Kept high-precision so emotional complaints about coursework ("stres tugas numpuk", "sering menunda
# mengerjakan tugas") are NOT falsely blocked.
_HOMEWORK_ACTION = (
    r"(?:"
    r"(?:tolong|bantu|coba|please|pls)\s+)?"
    r"(?:kerjakan|kerjain|bikinin|buatkan|buatin|tulisin|tuliskan|jawabin|jawabkan|"
    r"selesaikan|selesaiin|hitungkan|hitungin|rangkumkan|ringkaskan|terjemahkan|"
    r"translate|parafrase|paraphrase|debug|codingin|ngodingin|"
    r"(?:bantu|tolong|coba|minta)\s+(?:buat|bikin|tulis|jawab|hitung|rangkum|ringkas|revisi|koreksi|ngoding|coding|ngerjain|mengerjakan)|"
    r"(?:write|solve|do|finish|complete|code|build|generate|summarize|translate)\s+(?:my|this|me\s+an?|an?|the)?)"
)

_HOMEWORK_OBJECT = (
    r"(?:tugas|pr\b|pekerjaan\s+rumah|soal(?:\s+\w+)?|ujian|uts|uas|kuis|quiz|"
    r"esai|essay|makalah|paper|jurnal|skripsi|tesis|abstrak|bab\s*\d+|laporan|"
    r"ppt|powerpoint|presentasi|slide|kode|code|coding|koding|program|script|skrip|"
    r"algoritma|query\s+sql|html|css|python|java|javascript|c\+\+|php|"
    r"matematika|kalkulus|fisika|kimia|statistika|akuntansi|ekonomi|sejarah|"
    r"paragraf|artikel|homework|assignment)"
)

_HOMEWORK_REQUEST_PATTERNS = [
    re.compile(rf"\b{_HOMEWORK_ACTION}\b(?:\s+\w+){{0,4}}\s+\b{_HOMEWORK_OBJECT}\b", re.IGNORECASE),
    re.compile(
        r"\b(buatkan|buatin|bikinin|tuliskan|tulisin|kasih|berikan|write|generate)\s+"
        r"(saya\s+|aku\s+|gue\s+|gw\s+)?"
        r"(kode|code|program|script|skrip|fungsi|function|esai|essay|makalah|laporan|ppt|slide|abstrak|jawaban\s+soal)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(hitung|hitungkan|selesaikan|jawab|solve|calculate)\s+"
        r"(integral|turunan|limit|matriks|persamaan|soal\s+matematika|soal\s+fisika|soal\s+kimia)\b",
        re.IGNORECASE,
    ),
]

# Phrases describing struggle/procrastination with tasks (valid mental-health/time-management topics).
_STRUGGLE_CONTEXT_PATTERN = re.compile(
    r"\b(menunda|tunda|malas|susah|sulit|takut|stres|stress|capek|lelah|kewalahan|overwhelmed|burnout|bingung\s+mulai)"
    r"\s+(untuk\s+)?(mengerjakan|ngerjain|nulis|menulis|menyelesaikan|belajar)\b",
    re.IGNORECASE,
)


def detect_homework_request(text: str) -> bool:
    """Return True when the user explicitly asks the assistant to do/write/solve homework, essays, or code."""
    if not text or not text.strip():
        return False
    # If the user only describes procrastination/stress about doing tasks without an explicit do-it-for-me verb, allow it.
    cleaned = _STRUGGLE_CONTEXT_PATTERN.sub(" ", text)
    return any(pattern.search(cleaned) for pattern in _HOMEWORK_REQUEST_PATTERNS)


def build_homework_refusal_response() -> str:
    """Politely refuse assignment/task-completion requests while offering mental-health & stress support."""
    return (
        "Maaf, aku tidak bisa membantu mengerjakan tugas, menjawab soal, menulis makalah/esai, "
        "atau membuatkan kode program. Fokus TenangKampus hanya pada dukungan kesehatan mental dan "
        "manajemen stres mahasiswa.\n\n"
        "Kalau beban tugas ini sedang membuatmu kewalahan, cemas, atau susah mulai, kamu tetap "
        "boleh cerita di sini. Aku bisa bantu dengan:\n"
        "- Teknik relaksasi singkat untuk meredakan tegang\n"
        "- Strategi manajemen waktu dan cara mengatasi kebiasaan menunda\n"
        "- Skrining awal stres (WHO SRQ-20) atau informasi layanan konseling"
    )


def build_crisis_response(emergency_services_text: str) -> str:
    """Build a direct, supportive crisis response prioritizing immediate professional help."""
    return (
        "Terima kasih sudah berani menyampaikan apa yang sedang kamu rasakan. "
        "Kondisi yang kamu alami terdengar sangat berat, dan kamu tidak harus menghadapinya sendirian.\n\n"
        "Karena keselamatanmu adalah prioritas utama dan asisten AI ini bukan layanan terapi atau "
        "penanganan darurat, tolong segera hubungi tenaga profesional atau orang tepercaya di dekatmu "
        "saat ini juga:\n\n"
        f"{emergency_services_text}\n\n"
        "Jika kamu sedang sendirian, pertimbangkan untuk menghubungi keluarga, teman dekat, atau "
        "datang langsung ke IGD rumah sakit terdekat sekarang."
    )
