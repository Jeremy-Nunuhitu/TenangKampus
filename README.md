# TenangKampus: Asisten Kesehatan Mental & Manajemen Stres Mahasiswa

Aplikasi **Agentic AI Chatbot** berbasis **Python, LangGraph, NiceGUI, dan Streamlit** untuk mendukung edukasi kesehatan mental, skrining awal (**WHO SRQ-20**), dan pencarian layanan konseling bagi mahasiswa.

> **Disclaimer:** Aplikasi ini bersifat edukatif dan hanya menyediakan skrining awal menggunakan WHO SRQ-20, **bukan diagnosis medis/psikologis**. Dalam kondisi darurat, hubungi **Healing119 Kemenkes RI (119 ext. 8 / https://www.healing119.id)** atau IGD terdekat.

---

## Fitur Utama

### 1. Antarmuka Utama (`app_nicegui.py`, NiceGUI)
- **Percakapan chat-first & responsif** untuk ponsel maupun desktop, dilengkapi toggle mode terang/gelap yang tersimpan per browser.
- **Pintasan slash command** di kolom input: `/skrining`, `/relaksasi`, `/tidur`, `/konseling`, dan `/hapus`.
- **Kartu saran bertahap** (`[[SARAN: ...]]`, maksimal 4 kartu dengan tombol *Pandu langkah ini*) serta **pilihan langkah lanjutan** (`[[PILIHAN: ...]]`) agar jawaban ringkas dan mudah dibaca di layar kecil.
- **Skrining WHO SRQ-20** secara *inline* (1 pertanyaan per langkah langsung di percakapan saat diminta atau dipicu tool) maupun tampilan penuh 20 pertanyaan di halaman *Skrining SRQ-20*, lengkap dengan grafik profil 5 faktor gejala (Prasetio et al., 2022).
- **Direktori layanan konseling** dengan filter kategori (`darurat`, `puskesmas_bpjs`, `kampus`, `online`) dan pencarian teks.
- **Riwayat percakapan persisten per pengguna** di SQLite (`data/chat_history.db`, WAL mode) dengan isolasi `user_id` berbasis cookie sesi bertanda tangan, termasuk penyimpanan progres/hasil SRQ-20 per thread.
- **Pratinjau tautan Open Graph** (`assets/og-preview-v2.jpg`, 1200x630) dengan dukungan `GET`/`HEAD` serta header reverse proxy (`x-forwarded-proto`, `x-forwarded-host`).
- **Kredensial sisi server:** API key dibaca dari environment variable / `.env` / `.streamlit/secrets.toml` tanpa menampilkan input API key di UI.

### 2. Antarmuka Alternatif & Dashboard Analisis (`app.py`, Streamlit)
- Menyediakan 3 tab: **1. Chat Asisten AI**, **2. Skrining Awal (SRQ-20 WHO)**, dan **3. Dashboard Analisis Data**.
- Tab Dashboard otomatis menampilkan distribusi fitur numerik dan matriks korelasi saat `data/processed/student_stress_clean.csv` tersedia, disertai ringkasan direktori layanan konseling.
- Mendukung input `GROQ_API_KEY` / `GOOGLE_API_KEY` di sidebar (bila belum ada di Secrets/Env), dengan riwayat chat tersimpan sementara di sesi browser (`st.session_state`).

---

## Arsitektur Agent (LangGraph)

```text
User Input
   |
   v
[guardrail_node] (deterministik, sebelum LLM)
   |--(krisis / self-harm: prioritas tertinggi)--> Respon Empatik + Kontak Darurat (END)
   |--(permintaan kerjakan tugas/soal/kode)------> Penolakan Sopan + Tawaran Dukungan Stres (END)
   | (aman)
   v
[agent_node: Groq (openai/gpt-oss-120b) -> Gemini Fallback (gemini-3.6-flash)] <--+
   |                                                                              |
   |--(perlu tool)--> [tools_node] -----------------------------------------------+
   |                    1. cari_edukasi_relaksasi   (RAG lokal TF-IDF)
   |                    2. tampilkan_kuesioner_srq20 (pemicu kartu SRQ-20 inline)
   |                    3. hitung_skor_skrining     (skoring WHO SRQ-20 + 5 faktor + Item 17)
   |                    4. cari_layanan_konseling   (direktori CSV)
   |
   +--(selesai)-----> Ekstrak [[SARAN]] / [[PILIHAN]] -> Jawaban Akhir (END)
```

Detail mekanisme utama:
- **Guardrail 2 lapis (`src/guardrail.py` + `SYSTEM_PROMPT`):** Deteksi krisis *self-harm*/bunuh diri (Bahasa Indonesia & Inggris) selalu didahulukan sebelum deteksi permintaan pengerjaan tugas/esai/kode, keduanya berhenti sebelum memanggil LLM. Topik di luar kesehatan mental juga dibatasi melalui system prompt.
- **RAG Lokal (`src/rag.py`):** Menggunakan `RecursiveCharacterTextSplitter` (chunk 700, overlap 100) dan `TfidfVectorizer` (n-gram 1-2) + cosine similarity atas seluruh file `.md`/`.txt` di `data/knowledge_base/` (saat ini 25 dokumen Markdown, termasuk 4 dokumen inti dan 21 dokumen referensi di `data/knowledge_base/Dokumen knowlage base TEAM DSGA/`).
- **Skoring WHO SRQ-20 (`src/tools.py`):** 20 item biner (`0 = Tidak`, `1 = Ya`) untuk gejala 30 hari terakhir, ambang batas Kemenkes RI/Riskesdas `>= 6`, pemetaan 5 faktor gejala (*Energi*, *Kognitif*, *Depresi*, *Fisiologis*, *Kecemasan*), serta peringatan krisis wajib bila **Item 17 = Ya** meski skor total `< 6`.

---

## Struktur Proyek

```text
mental-health-assistant/
|-- app_nicegui.py                 # Antarmuka web utama (NiceGUI)
|-- app.py                         # Antarmuka alternatif & dashboard EDA (Streamlit)
|-- requirements.txt               # Dependensi Python
|-- assets/
|   +-- og-preview-v2.jpg          # Banner Open Graph (1200x630)
|-- data/
|   |-- knowledge_base/            # 25 dokumen Markdown edukasi & referensi untuk RAG
|   |-- layanan_konseling.csv      # Direktori hotline darurat & layanan konseling
|   |-- raw/                       # Dataset mentah Kaggle (untuk EDA)
|   |-- processed/                 # Dataset bersih hasil EDA (student_stress_clean.csv)
|   +-- README.md                  # Panduan pengisian folder data/
|-- notebooks/
|   +-- eda_dan_eksperimen.ipynb   # Notebook preprocessing, EDA, & eksperimen modul AI
|-- src/
|   |-- agent.py                   # Workflow LangGraph, fallback LLM, parser [[SARAN]]/[[PILIHAN]]
|   |-- guardrail.py               # Guardrail krisis, guardrail tugas/kode, & disclaimer
|   |-- history.py                 # Persistensi riwayat chat & state SRQ-20 (SQLite per user)
|   |-- rag.py                     # Retriever RAG lokal berbasis TF-IDF
|   +-- tools.py                   # 4 tool LangChain & logika skoring WHO SRQ-20
|-- tests/
|   +-- test_smoke.py              # Pengujian otomatis komponen inti, UI helper, & SQLite
+-- .streamlit/
    +-- secrets.toml.example       # Contoh template konfigurasi API key
```

---

## Cara Menjalankan Secara Lokal

**Prasyarat:** Python **3.11+** (diperlukan untuk modul standar `tomllib` pada `app_nicegui.py`).

1. Masuk ke folder proyek dan pasang dependensi:
   ```bash
   cd mental-health-assistant
   pip install -r requirements.txt
   ```
2. Konfigurasi API key (minimal satu dari `GROQ_API_KEY` atau `GOOGLE_API_KEY`; jika keduanya diisi, Groq menjadi primary dan Gemini menjadi fallback otomatis):
   - Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml` lalu isi key, **atau**
   - Simpan di file `.env` / environment variable sistem:
     ```env
     GROQ_API_KEY=...
     GOOGLE_API_KEY=...
     ```
   - Variabel opsional khusus `app_nicegui.py`:
     - `PORT`: port HTTP server (default `8080`).
     - `NICEGUI_NO_BROWSER=1`: mencegah browser terbuka otomatis saat menjalankan server.
     - `STORAGE_SECRET`: kunci penandatanganan cookie sesi pengguna (bila kosong, otomatis dibuat di `data/.storage_secret`).
3. Jalankan pengujian otomatis:
   ```bash
   python tests/test_smoke.py
   ```
4. Jalankan aplikasi:
   - **Versi utama (NiceGUI):**
     ```bash
     python app_nicegui.py
     ```
     Akses di `http://localhost:8080`.
   - **Versi alternatif + Dashboard EDA (Streamlit):**
     ```bash
     python -m streamlit run app.py
     ```

---

## Deployment

### NiceGUI (`app_nicegui.py`)
- Dapat dijalankan di VPS/container maupun diekspos melalui reverse proxy / Cloudflare Tunnel.
- Set environment variable `GROQ_API_KEY`, `GOOGLE_API_KEY`, `STORAGE_SECRET`, `PORT`, dan `NICEGUI_NO_BROWSER=1`.
- Aplikasi otomatis membaca `x-forwarded-proto` dan `x-forwarded-host` untuk membentuk URL absolut tag Open Graph.

### Streamlit Cloud (`app.py`)
1. Push folder `mental-health-assistant` ke repositori GitHub. Pastikan file sensitif dan runtime tidak ikut ter-commit (`.env`, `.streamlit/secrets.toml`, `data/.storage_secret`, `data/chat_history.db*`, `.nicegui/`, dan `project.md` sudah terdaftar di `.gitignore`).
2. Buka https://share.streamlit.io -> *New app* -> pilih repo dan file `app.py`.
3. Di menu **Advanced settings -> Secrets**, masukkan `GROQ_API_KEY` dan `GOOGLE_API_KEY` dalam format TOML.

---

## Pembagian Tugas Tim (5 Orang)

- **Orang 1 (Data & EDA):** Dataset Kaggle di `data/raw/`, notebook `notebooks/eda_dan_eksperimen.ipynb`, ekspor `data/processed/student_stress_clean.csv` (Bab 2.1, 3.1, 3.2).
- **Orang 2 (Konten & Layanan):** Kurasi `data/knowledge_base/` serta lengkapi dan verifikasi entri placeholder di `data/layanan_konseling.csv` (Bab 1, Daftar Pustaka).
- **Orang 3 (RAG & Tools):** Pengembangan `src/rag.py` dan 4 tool serta skoring WHO SRQ-20 di `src/tools.py` (Bab 2.3, sebagian Bab 3.3).
- **Orang 4 (LangGraph & Guardrail):** Pengembangan dan pengujian `src/guardrail.py` (krisis & ruang lingkup) serta `src/agent.py` (Bab 2.2, Bab 3.3).
- **Orang 5 (UI, Persistensi, Deploy & Media):** Antarmuka `app_nicegui.py` & `app.py`, persistensi SQLite `src/history.py`, deployment, screenshot, kompilasi Laporan PDF, Slide, & Video YouTube (Bab 3.4, Bab 4, Lampiran).
