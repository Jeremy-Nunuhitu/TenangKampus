# TenangKampus

<p align="center">
  <img src="assets/og-preview-v2.jpg" alt="TenangKampus Banner" width="640" />
</p>

**Asisten AI Pendukung Kesehatan Mental, Manajemen Stres, dan Skrining Awal WHO SRQ-20 bagi Mahasiswa Indonesia.**  
Dibangun dengan **Python, LangGraph, Hybrid Local RAG (FAISS + FastEmbed ONNX + TF-IDF), Streamlit, dan NiceGUI**.

> **Disclaimer Non-Diagnostik:** Aplikasi ini hanya menyediakan psikoedukasi manajemen stres dan skrining awal menggunakan instrumen **WHO SRQ-20**, **bukan diagnosis medis maupun psikologis**, serta tidak menggantikan konsultasi profesional. Dalam kondisi krisis atau darurat, segera hubungi **Healing119 Kemenkes RI (`119 ext. 8` / https://www.healing119.id)** atau kunjungi IGD rumah sakit terdekat.

---

## Pratinjau Antarmuka

| Beranda *Chat-First* (Mode Terang) | Psikoedukasi RAG & Kartu Saran Bertahap |
| :---: | :---: |
| ![Beranda Terang](docs/screenshots/01_beranda_terang.png) | ![Kartu Saran](docs/screenshots/03_chat_kartu_saran.png) |
| **Hasil WHO SRQ-20 & Profil 5 Faktor Gejala** | **Direktori Konseling, Sidebar SQLite, & Mode Gelap** |
| ![Hasil SRQ-20](docs/screenshots/07_skrining_penuh_hasil.png) | ![Mode Gelap & Konseling](docs/screenshots/08_direktori_konseling_gelap.png) |

---

## Fitur Utama

- **Percakapan *Chat-First* Minim Beban Kognitif:** Balasan psikoedukasi diringkas menjadi validasi empatik singkat yang diikuti **Dek Kartu Saran Bertahap** (`[[SARAN: ...]]`, maks. 4 langkah mikro dengan tombol *Pandu langkah ini*) atau chip tindak lanjut (`[[PILIHAN: ...]]`).
- **Pintasan Perintah Cepat (`/`):** Mengetik `/` di kolom pesan memunculkan menu perintah langsung (`/skrining`, `/relaksasi`, `/tidur`, `/konseling`, `/hapus`).
- **Guardrail Keamanan Deterministik Pra-LLM (`src/guardrail.py`):**
  - *Prioritas 1 — Krisis & Self-Harm:* Mendeteksi indikasi menyakiti diri/bunuh diri (Bahasa Indonesia & Inggris), menghentikan pemanggilan LLM (*short-circuit*), dan langsung menyajikan kontak darurat 24 jam **Healing119 Kemenkes RI**.
  - *Prioritas 2 — Batasan Akademik:* Menolak permintaan pengerjaan tugas kuliah, esai, soal ujian, atau kode program sebelum menyentuh LLM, sambil tetap melayani keluhan stres akademik dan prokrastinasi.
- **Skrining Awal WHO SRQ-20 (`src/tools.py`):** Tersedia sebagai *stepper inline* (1 pertanyaan per langkah di ruang chat) maupun halaman penuh 20 soal. Menggunakan ambang batas Kemenkes RI/Riskesdas (`skor >= 6`), pemetaan **5 Faktor Gejala** tervalidasi mahasiswa Indonesia (*Energi, Kognitif, Depresi, Fisiologis, Kecemasan* — Prasetio et al., 2022), serta *override* peringatan krisis wajib apabila **Item 17 = Ya** berapa pun skor totalnya.
- **Hybrid Local RAG (`src/rag.py`):** Menggabungkan pencarian vektor semantik **FAISS (`IndexFlatIP`) + FastEmbed ONNX** (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensi) dan kemiripan leksikal **TF-IDF** (*n-gram* 1–2) atas **25 dokumen referensi (2.064 *chunk*)**, lengkap dengan *fallback* otomatis ke TF-IDF bila modul vektor tidak tersedia.
- **Failover Penyedia LLM Otomatis (`src/agent.py`):** Mendukung **Groq (`openai/gpt-oss-120b`)** sebagai model utama dengan *automatic fallback* ke **Google Gemini (`gemini-3.6-flash`)** (atau sebaliknya melalui pengaturan UI).
- **Persistensi Multi-Pengguna & Pratinjau Open Graph:** Riwayat chat dan progres SRQ-20 disimpan per utas di **SQLite mode WAL** (`data/chat_history.db`) dengan isolasi sesi berbasis cookie bertanda tangan **HMAC-SHA256**, serta dukungan tag **Open Graph / Twitter Card** (`GET` & `HEAD`) untuk pratinjau tautan WhatsApp.

---

## Arsitektur Sistem

![Arsitektur LangGraph](docs/screenshots/diagram_arsitektur_langgraph.png)

### Tools Terikat pada Agen (`src/tools.py`)

| Nama Tool | Fungsi Utama |
| :--- | :--- |
| `cari_edukasi_relaksasi` | Mengambil *top-k* materi manajemen stres, *sleep hygiene*, manajemen waktu, dan relaksasi dari *Hybrid RAG* lokal. |
| `tampilkan_kuesioner_srq20` | Memicu kartu kuesioner interaktif WHO SRQ-20 langsung di halaman percakapan tanpa mengetik angka biner manual. |
| `hitung_skor_skrining` | Menghitung skor total WHO SRQ-20 (0–20), rincian 5 faktor gejala EFA, dan bendera keselamatan Item 17. |
| `cari_layanan_konseling` | Memfilter direktori `data/layanan_konseling.csv` berdasarkan wilayah dan kategori (`darurat`, `puskesmas_bpjs`, `kampus`, `online`). |

### Pipeline Knowledge Base (`scripts/`)

![Pipeline RAG](docs/screenshots/diagram_pipeline_rag.png)

---

## Struktur Proyek

```text
TenangKampus/
|-- app.py                         # Entrypoint utama Streamlit ASGI + injeksi Open Graph
|-- ui_app.py                      # Pengatur tata letak, tema, cookie, & router halaman Streamlit
|-- app_nicegui.py                 # Antarmuka web alternatif mandiri berbasis FastAPI/NiceGUI
|-- requirements.txt               # Daftar dependensi Python
|-- assets/
|   +-- og-preview-v2.jpg          # Banner pratinjau Open Graph (1200x630, <100 KB)
|-- ui/
|   |-- browser.py                 # Penandatanganan cookie HMAC-SHA256 & komponen JS popup '/'
|   |-- chrome.py                  # Sidebar riwayat chat, topbar, & kontrol penyedia AI
|   |-- state.py                   # Manajemen sesi, eksekusi slash command, & pemanggilan agen
|   |-- styles.py                  # Token warna mode terang/gelap & pemuat CSS
|   |-- styles.css                 # Stylesheet antarmuka responsif
|   +-- views.py                   # Tampilan chat, stepper SRQ-20 inline, halaman SRQ-20, & konseling
|-- src/
|   |-- agent.py                   # Workflow StateGraph LangGraph, failover LLM, & parser metadata
|   |-- guardrail.py               # Deteksi krisis self-harm, blokir tugas/kode, & disclaimer
|   |-- history.py                 # Penyimpanan riwayat percakapan & SRQ-20 berbasis SQLite WAL
|   |-- rag.py                     # Retriever Hybrid FAISS + FastEmbed ONNX + TF-IDF fallback
|   +-- tools.py                   # 4 tool LangChain & skoring WHO SRQ-20 (5 faktor + Item 17)
|-- scripts/
|   |-- clean_knowledge_base.py    # Sanitasi artefak konversi PDF-ke-Markdown
|   |-- chunk_knowledge_base.py    # Pemecahan dokumen sadar-subjudul & tabel ke JSONL
|   +-- build_faiss_index.py       # Pembangun indeks vektor kb.faiss ber-checkpoint resumable
|-- data/
|   |-- knowledge_base/            # 25 dokumen Markdown edukasi & literatur ilmiah kesehatan mental
|   |-- kb_chunks.jsonl            # 2.064 potongan teks ber-metadata hasil chunking
|   |-- faiss_index/               # Indeks vektor kb.faiss & metadata checksum SHA-256
|   +-- layanan_konseling.csv      # Direktori hotline darurat & layanan konseling
|-- docs/
|   +-- screenshots/               # Dokumentasi visual antarmuka & diagram arsitektur
+-- tests/
    +-- test_smoke.py              # 7 suite pengujian otomatis komponen, UI helper, & SQLite
```

---

## Instalasi & Menjalankan Lokal

### 1. Prasyarat & Instalasi Paket
Memerlukan **Python 3.11+**.

```bash
pip install -r requirements.txt
```

### 2. Konfigurasi API Key
Minimal isi **salah satu** dari `GROQ_API_KEY` atau `GOOGLE_API_KEY` (jika keduanya terisi, sistem otomatis mengaktifkan *failover*):

- **Opsi A (`.streamlit/secrets.toml`):** Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`, lalu isi key Anda.
- **Opsi B (`.env` / Environment Variable):**
  ```env
  GROQ_API_KEY=gsk_...
  GOOGLE_API_KEY=AIza...
  ```

### 3. Jalankan Pengujian Otomatis
```bash
python tests/test_smoke.py
```

### 4. Jalankan Aplikasi Web
- **Antarmuka Utama (Streamlit ASGI + Open Graph):**
  ```bash
  python -m streamlit run app.py
  ```
  Akses di `http://localhost:8501`.

- **Antarmuka Alternatif (NiceGUI):**
  ```bash
  python app_nicegui.py
  ```
  Akses di `http://localhost:8080` (mendukung variabel opsional `PORT`, `NICEGUI_NO_BROWSER=1`, dan `STORAGE_SECRET`).

### 5. Pembaruan Indeks Knowledge Base (Opsional)
Indeks `data/kb_chunks.jsonl` dan `data/faiss_index/kb.faiss` sudah tersedia di repositori. Jalankan perintah berikut hanya jika Anda menambah atau mengubah dokumen `.md` di `data/knowledge_base/`:

```bash
python scripts/clean_knowledge_base.py
python scripts/chunk_knowledge_base.py
python scripts/build_faiss_index.py
```

---

## Deployment & Keamanan

- **Reverse Proxy / Cloudflare Tunnel / VPS:** Baik `app.py` maupun `app_nicegui.py` membaca header `x-forwarded-proto` dan `x-forwarded-host` secara otomatis agar URL gambar Open Graph tetap valid di balik HTTPS proxy. Set `TENANGKAMPUS_STORAGE_SECRET` (Streamlit) atau `STORAGE_SECRET` (NiceGUI) agar tanda tangan cookie sesi tetap konsisten lintas *restart* kontainer.
- **Streamlit Community Cloud:** Pastikan memilih berkas utama `app.py` (atau `ui_app.py`) dan masukkan `GROQ_API_KEY` serta `GOOGLE_API_KEY` pada menu **App settings → Secrets**.
- **Perlindungan Data Sensitif:** Berkas `.env`, `.streamlit/secrets.toml`, `data/.storage_secret`, dan `data/chat_history.db*` telah dikecualikan di `.gitignore` agar kredensial serta riwayat percakapan pengguna tidak ikut ter-*commit*.

---

## Referensi Klinis Utama

- **World Health Organization (1994).** *A User's Guide to the Self Reporting Questionnaire (SRQ).* Geneva: WHO.
- **Prasetio, C. E., Triwahyuni, A., & Siswadi, A. G. P. (2022).** *Psychometric Properties of Self-Report Questionnaire-20 (SRQ-20) Indonesian Version.* Jurnal Psikologi, Universitas Padjadjaran.
- **Kementerian Kesehatan Republik Indonesia.** Standar ambang batas skrining kesehatan jiwa Riskesdas (`SRQ-20 >= 6`) & layanan pertolongan pertama psikologis **Healing119** (`119 ext. 8` / https://www.healing119.id).
