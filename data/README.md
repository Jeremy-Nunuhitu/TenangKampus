# Panduan Folder `data/`

- `raw/` — Letakkan dataset mentah publik dari Kaggle di sini (contoh: *Student Stress Factors* atau *Student Mental Health*).
- `processed/` — Simpan hasil data bersih dari `notebooks/eda_dan_eksperimen.ipynb` dengan nama `student_stress_clean.csv` agar otomatis dibaca oleh **Tab Dashboard Analisis** di `app.py`.
- `layanan_konseling.csv` — Direktori layanan konseling dan hotline. Baris bertanda `[PERLU DIISI TIM]` / `[PERLU VERIFIKASI TIM]` wajib dilengkapi dan diverifikasi oleh Orang 2 sebelum deployment final.
- `knowledge_base/` — Dokumen materi edukasi `.md` yang diindeks oleh `src/rag.py`.
