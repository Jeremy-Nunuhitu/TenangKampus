# TenangKampus — Asisten Kesehatan Mental & Manajemen Stres Mahasiswa

Aplikasi **Agentic AI Chatbot** berbasis **Python, LangGraph, dan Streamlit** untuk mendukung edukasi kesehatan mental, skrining awal (**WHO SRQ-20**), dan pencarian layanan konseling bagi mahasiswa.

> **Disclaimer:** Aplikasi ini bersifat edukatif dan hanya menyediakan skrining awal, **bukan diagnosis medis/psikologis**. Dalam kondisi darurat, hubungi **Healing119 Kemenkes RI (119 ext. 8 / https://www.healing119.id)** atau IGD terdekat.

---

## Arsitektur Agent (LangGraph)

```text
User Input
   │
   ▼
[guardrail_node] ──(terdeteksi krisis/self-harm)──► Respon Empatik + Kontak Darurat (END)
   │ (aman)
   ▼
[agent_node: Groq Primary -> Gemini Fallback] ◄──┐
   │                                             │
   ├──(perlu tool)──► [tools_node] ──────────────┘
   │                    1. cari_edukasi_relaksasi (RAG lokal)
   │                    2. hitung_skor_skrining (WHO SRQ-20)
   │                    3. cari_layanan_konseling (CSV)
   │
   └──(selesai)────► Jawaban Akhir + Disclaimer (END)
```

---

## Cara Menjalankan Secara Lokal

1. Masuk ke folder proyek dan pasang dependensi:
   ```bash
   cd mental-health-assistant
   pip install -r requirements.txt
   ```
2. Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`, lalu isi `GOOGLE_API_KEY` dan `GROQ_API_KEY`.
3. Jalankan pengujian otomatis:
   ```bash
   python tests/test_smoke.py
   ```
4. Jalankan aplikasi Streamlit:
   ```bash
   python -m streamlit run app.py
   ```

## Deploy ke Streamlit Cloud
1. Push folder `mental-health-assistant` ke repositori GitHub (pastikan `.streamlit/secrets.toml` dan `project.md` tidak ikut ter-upload).
2. Buka https://share.streamlit.io → *New app* → pilih repo & file `app.py`.
3. Di menu **Advanced settings → Secrets**, masukkan `GOOGLE_API_KEY` dan `GROQ_API_KEY` dalam format TOML.

## Pembagian Tugas Tim (5 Orang)
- **Orang 1 (Data & EDA):** Dataset Kaggle di `data/raw/`, notebook `notebooks/eda_dan_eksperimen.ipynb`, ekspor `data/processed/student_stress_clean.csv` (Bab 2.1, 3.1, 3.2).
- **Orang 2 (Konten & Layanan):** Lengkapi & verifikasi `data/knowledge_base/*.md` dan `data/layanan_konseling.csv` (Bab 1, Daftar Pustaka).
- **Orang 3 (RAG & Tools):** Pengembangan `src/rag.py` & `src/tools.py` (Bab 2.3, sebagian Bab 3.3).
- **Orang 4 (LangGraph & Guardrail):** Pengembangan & pengujian `src/guardrail.py` & `src/agent.py` (Bab 2.2, Bab 3.3).
- **Orang 5 (Streamlit, Deploy & Media):** UI `app.py`, deploy Streamlit Cloud, screenshot, kompilasi Laporan PDF, Slide, & Video YouTube (Bab 3.4, Bab 4, Lampiran).
