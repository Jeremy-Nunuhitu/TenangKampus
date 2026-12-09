"""Agent tools: RAG psychoeducation, WHO SRQ-20 screening, and counseling lookup."""

import csv
from pathlib import Path

from langchain_core.tools import tool

from src.guardrail import DISCLAIMER_SHORT
from src.rag import DATA_DIR, get_rag_retriever

COUNSELING_CSV_PATH = DATA_DIR / "layanan_konseling.csv"

# Self-Report Questionnaire-20 (SRQ-20) developed by WHO (1994).
# Indonesian version validated on 674 Indonesian university students by
# Prasetio, Triwahyuni, & Siswadi (2022), Universitas Padjadjaran.
SRQ20_CUTOFF = 6  # Kemenkes RI / Riskesdas cut-off point (5/6 -> score >= 6 indicates distress)
SRQ20_CRISIS_ITEM_INDEX = 16  # Item 17 (0-indexed): thoughts of ending life

SRQ20_OPTIONS = {
    0: "Tidak (0)",
    1: "Ya (1)",
}

SRQ20_QUESTIONS = [
    "1. Apakah Saudara sering mengalami sakit kepala?",
    "2. Apakah nafsu makan Saudara menurun?",
    "3. Apakah Saudara tidak bisa tidur nyenyak?",
    "4. Apakah Saudara mudah merasa takut?",
    "5. Apakah tangan Saudara gemetar?",
    "6. Apakah Saudara merasa cemas/tegang/khawatir?",
    "7. Apakah pencernaan Saudara buruk?",
    "8. Apakah Saudara mengalami kesulitan untuk berpikir jernih?",
    "9. Apakah Saudara merasa tidak bahagia?",
    "10. Apakah Saudara lebih sering menangis dari biasanya?",
    "11. Apakah Saudara sulit menikmati kegiatan sehari-hari?",
    "12. Apakah Saudara merasa kesulitan untuk mengambil keputusan?",
    "13. Apakah hasil kerja sehari-hari Saudara memburuk?",
    "14. Apakah Saudara kehilangan minat untuk melakukan hal yang bermanfaat dalam hidup?",
    "15. Apakah Saudara kehilangan minat untuk melakukan berbagai macam hal?",
    "16. Apakah Saudara merasa sebagai orang yang tidak berharga?",
    "17. Apakah Saudara memiliki pemikiran untuk mengakhiri hidup?",
    "18. Apakah Saudara merasa lelah sepanjang waktu?",
    "19. Apakah Saudara merasakan perasaan tidak nyaman di perut?",
    "20. Apakah Saudara mudah merasa lelah?",
]

# 5-factor EFA symptom clustering from Prasetio et al. (2022), Table 1 (0-indexed).
# Items 8, 10, and 15 (0-indexed: 7, 9, 14) are outside the 5 EFA factors due to low/cross-loading
# but remain part of the validated 20-item one-factor WHO (1994) total score.
SRQ20_FACTORS = {
    "Energi": [0, 1, 2, 10, 17, 19],
    "Kognitif": [11, 12, 13],
    "Depresi": [8, 15, 16],
    "Fisiologis": [6, 18],
    "Kecemasan": [3, 4, 5],
}

SRQ20_REFERENCE = (
    "WHO (1994) Self-Report Questionnaire-20 (SRQ-20); versi Bahasa Indonesia tervalidasi pada "
    "mahasiswa Indonesia oleh Prasetio, Triwahyuni, & Siswadi (2022); ambang batas Kemenkes RI/Riskesdas (skor >= 6)."
)


def score_srq20(answers: list[int]) -> dict:
    """Compute WHO SRQ-20 total score (0-20), 5-factor breakdown, and Item 17 crisis safety flag."""
    if not isinstance(answers, list) or len(answers) != 20:
        raise ValueError("Jawaban SRQ-20 harus berisi tepat 20 angka biner (0 = Tidak, 1 = Ya).")

    for i, val in enumerate(answers):
        if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
            raise ValueError(f"Nilai pada item ke-{i + 1} tidak valid ({val}); harus 0 (Tidak) atau 1 (Ya).")

    total = sum(answers)
    crisis_flag = answers[SRQ20_CRISIS_ITEM_INDEX] == 1

    factor_scores = {}
    for name, indices in SRQ20_FACTORS.items():
        score = sum(answers[idx] for idx in indices)
        factor_scores[name] = {
            "score": score,
            "max": len(indices),
            "ratio": round(score / len(indices), 2),
        }

    dominant_factors = [
        name
        for name, info in sorted(
            factor_scores.items(),
            key=lambda kv: (kv[1]["ratio"], kv[1]["score"]),
            reverse=True,
        )
        if info["score"] > 0
    ]

    if crisis_flag:
        category = "Perlu Perhatian Segera (Indikasi Krisis — Item 17)"
        recommendation = (
            "Kamu menjawab 'Ya' pada pertanyaan mengenai pemikiran untuk mengakhiri hidup (Item 17). "
            "Keselamatanmu adalah prioritas utama. Tolong segera hubungi tenaga profesional atau layanan "
            "darurat saat ini juga: **Healing119 Kemenkes RI (Telepon 119 ext. 8 / https://www.healing119.id)** "
            "atau kunjungi IGD rumah sakit terdekat."
        )
    elif total >= SRQ20_CUTOFF:
        category = f"Terindikasi Distres Psikologis (Skor >= {SRQ20_CUTOFF})"
        dominant_str = ", ".join(dominant_factors[:3]) if dominant_factors else "gejala umum"
        recommendation = (
            f"Skor SRQ-20 kamu berada pada atau di atas ambang batas skrining Kemenkes RI ({SRQ20_CUTOFF}/20), "
            f"dengan keluhan menonjol pada klaster: **{dominant_str}**. Ini **bukan diagnosis**, tetapi "
            "sangat disarankan untuk berkonsultasi dengan unit konseling kampus, psikolog klinis di "
            "Puskesmas/RSUD, atau tenaga profesional kesehatan jiwa untuk asesmen lebih lanjut."
        )
    else:
        category = f"Di Bawah Ambang Batas Skrining (Skor 0–{SRQ20_CUTOFF - 1})"
        recommendation = (
            f"Skor total SRQ-20 kamu berada di bawah ambang batas skrining umum ({SRQ20_CUTOFF}/20). "
            "Tetap jaga kualitas tidur, manajemen waktu, dan teknik relaksasi ringan. Jika keluhan "
            "tertentu tetap terasa mengganggu aktivitas kuliah, kamu tetap boleh berdiskusi dengan konselor kampus."
        )

    return {
        "total_score": total,
        "max_score": 20,
        "cutoff": SRQ20_CUTOFF,
        "category": category,
        "crisis_flag": crisis_flag,
        "factor_scores": factor_scores,
        "dominant_factors": dominant_factors,
        "recommendation": recommendation,
        "reference": SRQ20_REFERENCE,
        "disclaimer": DISCLAIMER_SHORT,
    }


def lookup_counseling_services(
    wilayah: str = "",
    kategori: str = "",
    csv_path: Path = COUNSELING_CSV_PATH,
) -> str:
    """Read and filter counseling directory from CSV."""
    path = Path(csv_path)
    if not path.exists():
        return (
            "Direktori layanan konseling belum ditemukan. Untuk kondisi darurat, segera hubungi "
            "**Healing119 Kemenkes RI (Telepon 119 ext. 8 / https://www.healing119.id)** atau IGD terdekat."
        )

    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    kat_q = kategori.strip().lower()
    wil_q = wilayah.strip().lower()

    filtered = rows
    if kat_q:
        kat_matches = [r for r in filtered if kat_q in r.get("kategori", "").lower()]
        if kat_matches:
            filtered = kat_matches

    if wil_q:
        wil_matches = [
            r
            for r in filtered
            if wil_q in r.get("wilayah", "").lower() or "nasional" in r.get("wilayah", "").lower()
        ]
        if wil_matches:
            filtered = wil_matches

    if not filtered:
        filtered = rows

    lines = []
    for r in filtered:
        lines.append(
            f"- **{r['nama_layanan']}** ({r['kategori']} | {r['wilayah']} | {r['biaya']})\n"
            f"  - Kontak: {r['kontak']}\n"
            f"  - Jam layanan: {r['jam_layanan']}\n"
            f"  - Keterangan: {r['keterangan']}"
        )
    return "\n".join(lines)


@tool
def cari_edukasi_relaksasi(topik: str) -> str:
    """Cari materi edukasi kesehatan mental mahasiswa, SRQ-20, manajemen stres, sleep hygiene, atau teknik relaksasi dari knowledge base lokal."""
    retriever = get_rag_retriever()
    hits = retriever.search(topik, top_k=3)
    if not hits:
        return (
            "Tidak ditemukan potongan materi spesifik di knowledge base untuk topik tersebut. "
            "Sampaikan jawaban umum yang aman dan sarankan pengguna menanyakan topik seperti "
            "teknik pernapasan, grounding, sleep hygiene, atau manajemen tugas."
        )

    sections = []
    for hit in hits:
        sections.append(f"[Sumber: {hit['source']} | skor={hit['score']}]\n{hit['content']}")
    return "\n\n---\n\n".join(sections)


@tool
def hitung_skor_skrining(skor_jawaban: list[int]) -> str:
    """Hitung skor skrining awal WHO SRQ-20 (Self-Report Questionnaire-20). Masukkan daftar tepat 20 angka biner (0 = Tidak, 1 = Ya) untuk gejala dalam 30 hari terakhir."""
    try:
        result = score_srq20(skor_jawaban)
    except ValueError as exc:
        return f"Input tidak valid: {exc}"

    factor_lines = "\n".join(
        f"  - {name}: {info['score']}/{info['max']}" for name, info in result["factor_scores"].items()
    )
    emergency_block = ""
    if result["crisis_flag"]:
        emergency_block = (
            "\n- PERINGATAN KRISIS (Item 17 = Ya): Segera arahkan pengguna ke layanan darurat:\n"
            + lookup_counseling_services(kategori="darurat")
        )

    return (
        f"Hasil Skrining Awal WHO SRQ-20:\n"
        f"- Skor Total: {result['total_score']} / {result['max_score']} (Ambang batas Kemenkes RI: >= {result['cutoff']})\n"
        f"- Kategori: {result['category']}\n"
        f"- Indikasi Krisis (Item 17): {'YA' if result['crisis_flag'] else 'Tidak'}\n"
        f"- Rincian 5 Faktor Gejala (Prasetio et al., 2022):\n{factor_lines}\n"
        f"- Saran Awal: {result['recommendation']}"
        f"{emergency_block}\n"
        f"- Referensi: {result['reference']}\n"
        f"- Disclaimer: {result['disclaimer']}"
    )


@tool
def tampilkan_kuesioner_srq20() -> str:
    """Panggil LANGSUNG tanpa konfirmasi ulang untuk menampilkan kuesioner interaktif WHO SRQ-20 di halaman percakapan setiap kali pengguna meminta tes stres/skrining/kuesioner, atau menyetujui tawaran skrining sebelumnya."""
    return (
        "Kuesioner interaktif WHO SRQ-20 (20 pertanyaan untuk gejala 30 hari terakhir) sudah ditampilkan "
        "langsung di kartu kuesioner di bawah pesan ini. Sampaikan pengantar singkat dan hangat (1-2 kalimat) "
        "bahwa pengguna bisa langsung mengisinya di kartu di bawah ini sesuai kondisi 30 hari terakhir. "
        "JANGAN meminta konfirmasi ulang dan JANGAN meminta pengguna mengetik 20 angka biner (0/1)."
    )


@tool
def cari_layanan_konseling(wilayah: str = "", kategori: str = "") -> str:
    """Cari daftar layanan konseling dan hotline kesehatan mental. Parameter opsional: wilayah (mis. 'Nasional', 'Kampus') dan kategori ('darurat', 'kampus', 'puskesmas_bpjs', 'online')."""
    return lookup_counseling_services(wilayah=wilayah, kategori=kategori)


ALL_TOOLS = [
    cari_edukasi_relaksasi,
    tampilkan_kuesioner_srq20,
    hitung_skor_skrining,
    cari_layanan_konseling,
]
