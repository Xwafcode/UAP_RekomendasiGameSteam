# Prediksi Rekomendasi Game dari Teks Ulasan Steam Menggunakan LSTM dan DistilBERT Berbasis Web

## Deskripsi Proyek

Proyek ini membangun aplikasi web kustom berbasis Flask dengan frontend HTML, CSS, dan JavaScript murni untuk memprediksi apakah sebuah teks ulasan game Steam berbahasa Inggris tergolong direkomendasikan atau tidak direkomendasikan. Sistem membandingkan dua model deep learning secara berdampingan, yaitu BiLSTM sebagai model pembanding dan DistilBERT sebagai model utama berbasis transformer.

Dataset yang digunakan adalah `GianLucaSpagnolo/Steam_Reviews_Dataset_2021` (berkas `steam_reviews.csv`, 23 kolom, 28 bahasa, sekitar 21,7 juta baris). Pengambilan data dilakukan secara streaming per chunk agar tidak membebani memori hingga terkumpul 200.000 ulasan bahasa Inggris seimbang dari 76 game unik (dengan batas maksimal 3.000 ulasan per game per kelas). Setelah pembersihan teks lanjutan, penghapusan duplikat, dan penyeimbangan ulang kelas, diperoleh 197.268 ulasan bersih yang dibagi secara stratified tanpa kebocoran data:

| Split | Total Data | Direkomendasikan (1) | Tidak Direkomendasikan (0) | Rata-rata Kata | Median Kata |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train (80%) | 157.814 | 78.907 | 78.907 | 71,55 | 28,0 |
| Val (10%) | 19.727 | 9.864 | 9.863 | 72,08 | 28,0 |
| Test (10%) | 19.727 | 9.863 | 9.864 | 72,48 | 28,0 |

Hasil pemeriksaan irisan `text_clean` antar split menunjukkan nol kebocoran (`train vs val = 0`, `train vs test = 0`, `val vs test = 0`).

Fitur utama di dalam antarmuka web bertema gelap ala Steam mencakup:
1. **Prediksi Ulasan**: menampilkan hasil klasifikasi dan probabilitas dari `BiLSTM_Tuned` serta `DistilBERT` secara berdampingan untuk teks ulasan yang sama.
2. **Sorotan Kata Berbasis LIME**: menandai kata yang mendorong prediksi ke kelas direkomendasikan (hijau) dan tidak direkomendasikan (merah), lengkap dengan daftar bobot kontribusi teratas.
3. **Rekomendasi Game**: mencari game paling relevan dari 48 game berulasan positif menggunakan TF-IDF dan cosine similarity, lengkap dengan gambar banner lokal, rasio sentimen positif, dan cuplikan ulasan.
4. **Mini Game Semantris Blocks**: permainan asosiasi kata menggunakan representasi semantik LSA (96 dimensi) yang dilatih dari 80.000 ulasan Steam, dengan animasi gravitasi, penghancuran balok, dan partikel.
5. **Statistik Game**: memilih salah satu dari 76 game untuk melihat perbandingan jumlah ulasan positif vs negatif, rata-rata dan median panjang kata, kata kunci dominan, serta filter contoh ulasan.

Struktur folder utama repositori:

```text
.
├── app/
│   ├── app.py
│   ├── model_service.py
│   ├── templates/index.html
│   └── static/
│       ├── css/style.css
│       ├── js/
│       │   ├── main.js
│       │   ├── blocks_game.js
│       │   └── game_stats.js
│       └── images/games/
├── notebooks/
│   ├── 01_eksplorasi_dataset.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_indeks_rekomendasi.ipynb
│   ├── 04_semantris_blocks.ipynb
│   └── 05_statistik_per_game.ipynb
├── training/
│   ├── train_lstm.ipynb
│   ├── train_distilbert.ipynb
│   └── train_distilbert_local.ipynb
├── outputs/
│   ├── figures/
│   └── metrics/
├── models/
├── pyproject.toml
├── requirements.txt
├── Dockerfile
├── Procfile
└── README.md
```

## Langkah Instalasi

### Prasyarat
- Python 3.10 atau lebih baru
- PDM (disarankan untuk manajemen dependensi lokal) atau pip

### 1. Kloning Repositori dan Instalasi Dependensi
```powershell
git clone https://github.com/Xwafcode/UAP_RekomendasiGameSteam.git
cd UAP_RekomendasiGameSteam
```

Menggunakan PDM:

```powershell
pdm install
```

Atau menggunakan pip dengan `requirements.txt` (khusus menjalankan aplikasi web):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Apabila dependensi (termasuk PyTorch CUDA) sudah terpasang di Python utama sistem, arahkan PDM ke interpreter tersebut agar tidak mengunduh ulang paket:

```powershell
pdm use -f "C:\path\ke\python.exe"
```

### 2. Menyiapkan Data dan Melatih Model
Jika ingin mereproduksi proses dari awal dengan arsip `Steam_Reviews_Dataset_2021.zip` di folder proyek:
1. Jalankan `notebooks/01_eksplorasi_dataset.ipynb` untuk eksplorasi skema dan pengambilan 200.000 ulasan bahasa Inggris.
2. Jalankan `notebooks/02_preprocessing.ipynb` untuk pembersihan lanjutan dan pembagian data stratified.
3. Jalankan `training/train_lstm.ipynb` untuk melatih `LSTM_Baseline` dan `BiLSTM_Tuned`.
4. Jalankan `training/train_distilbert_local.ipynb` (jika memiliki GPU lokal) atau unggah `training/train_distilbert.ipynb` ke Google Colab (runtime GPU T4) untuk fine-tuning DistilBERT.
5. Jalankan `notebooks/03_indeks_rekomendasi.ipynb`, `notebooks/04_semantris_blocks.ipynb`, dan `notebooks/05_statistik_per_game.ipynb` untuk membangun indeks fitur tambahan.

### 3. Menghubungkan Bobot DistilBERT dari Hugging Face Hub
Bobot besar model (`models/lstm_best.pt` sekitar 17,2 MB dan `models/distilbert_best` sekitar 256,1 MB) tidak dikomit ke GitHub dan sudah diabaikan di `.gitignore`. Untuk memuat DistilBERT langsung dari Hugging Face Hub, atur variabel lingkungan sebelum menyalakan server:

```powershell
$env:DISTILBERT_MODEL_ID="theworldisugly/steam-review-distilbert"
```

Jika folder `models/distilbert_best` sudah ada secara lokal, aplikasi akan langsung membacanya secara otomatis tanpa perlu mengatur variabel lingkungan tersebut.

### 4. Menjalankan Aplikasi Web Secara Lokal

```powershell
pdm run web
```

Atau langsung dengan Python:

```powershell
python app/app.py
```

Setelah server aktif, buka `http://127.0.0.1:5000` di peramban.

Endpoint API yang tersedia:
- `GET /api/health`
- `POST /api/predict`
- `GET /api/games`
- `POST /api/recommend`
- `GET /api/blocks/words`
- `POST /api/blocks/rank`
- `GET /api/stats/games`
- `GET /api/stats/game/<app_id>`

## Deskripsi Model

### 1. BiLSTM (Model Pembanding)
Model dilatih menggunakan input kolom `text_clean` (huruf kecil tanpa tanda baca) dengan kosakata 30.000 token yang dibangun hanya dari data latih (`train.csv`). Arsitektur terbaik (`BiLSTM_Tuned`) terdiri atas:
- Lapisan embedding 128 dimensi dengan `dropout = 0,35`
- Bidirectional LSTM 2 lapis dengan `hidden_dim = 128` (total 256 dimensi per langkah waktu)
- Penggabungan `mean_pool` dan `max_pool` (512 dimensi) sebelum lapisan linear klasifikasi biner
- Optimasi AdamW (`lr = 1e-3`, `weight_decay = 1e-4`), `ReduceLROnPlateau`, gradient clipping `1,0`, panjang maksimum 200 token, dan early stopping

### 2. DistilBERT (Model Utama)
Model menggunakan `distilbert-base-uncased` yang di-fine-tune menggunakan input kolom `text_transformer` (tetap mempertahankan kapitalisasi serta tanda baca alami setelah menghapus BBCode, HTML, dan tautan spam). Arsitektur terbaik (`DistilBERT_Tuned`) dilatih dengan:
- Seluruh 157.814 ulasan latih seimbang
- Mixed precision (`fp16`) dan dynamic padding berbasis length bucketing
- Panjang maksimum 160 token, `batch_size = 32`, `lr = 3e-5`, `weight_decay = 0,01`, warmup 8%, penjadwalan cosine, dan gradient clipping `1,0`

### 3. Penjelas Kata (LIME) dan Indeks Pendukung
- **LIME (`LimeTextExplainer`)**: menghasilkan bobot pengaruh tiap kata terhadap kelas direkomendasikan dengan perturbasi teks (240 sampel untuk BiLSTM, 120 sampel untuk DistilBERT).
- **TF-IDF dan Cosine Similarity**: dipakai pada fitur rekomendasi game berdasarkan ulasan positif 48 game yang terindeks.
- **LSA (TF-IDF + TruncatedSVD 96 dimensi)**: dipakai pada mini game Semantris Blocks untuk mengukur kedekatan makna antar kata dari 80.000 ulasan Steam.

## Hasil dan Analisis

### Rekapitulasi Eksperimen dan Upaya Peningkatan Akurasi
Seluruh eksperimen dievaluasi pada data uji yang sama (`test.csv`, 19.727 baris seimbang):

| Model | Eksperimen | Perubahan Utama | Max Len | Epoch | Val Acc | Val F1 | Test Acc | Test Prec | Test Rec | Test F1 | Durasi |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | `LSTM_Baseline` | LSTM 1 arah, pooling last, tanpa scheduler dan weight decay | 160 | 4 | 0,8854 | 0,8858 | 0,8818 | 0,8861 | 0,8763 | 0,8812 | 84,60 dtk |
| LSTM | `BiLSTM_Tuned` | BiLSTM 2 lapis, pooling mean+max, dropout 0,35, weight decay 1e-4, ReduceLROnPlateau, clip grad 1,0 | 200 | 6 | 0,8968 | 0,8981 | 0,8919 | 0,8860 | 0,8995 | 0,8927 | 254,76 dtk |
| DistilBERT | `DistilBERT_Baseline` | 80.000 sampel seimbang, lr 2e-5, tanpa weight decay, linear schedule | 128 | 1 | 0,8918 | 0,8912 | 0,8909 | 0,8943 | 0,8865 | 0,8904 | 422,57 dtk |
| DistilBERT | `DistilBERT_Tuned` | 157.814 sampel penuh, lr 3e-5, weight decay 0,01, warmup 8%, cosine schedule, clip grad 1,0 | 160 | 1 | 0,9098 | 0,9102 | 0,9068 | 0,9042 | 0,9101 | 0,9071 | 912,63 dtk |

### Perbandingan Model Terbaik pada Data Uji

| Model | Accuracy | Precision | Recall | F1-Score | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BiLSTM_Tuned` | 0,8919 | 0,8860 | 0,8995 | 0,8927 | 8.723 | 1.141 | 991 | 8.872 |
| `DistilBERT_Tuned` | 0,9068 | 0,9042 | 0,9101 | 0,9071 | 8.913 | 951 | 887 | 8.976 |

Analisis hasil:
- Tuning arsitektur dan regularisasi pada LSTM meningkatkan Test Accuracy sebesar +1,01% (88,18% ke 89,19%) dan Test F1-Score sebesar +1,15% (88,12% ke 89,27%).
- Penambahan data latih penuh, panjang token lebih besar, `weight_decay`, warmup, dan cosine schedule pada DistilBERT meningkatkan Test Accuracy sebesar +1,59% (89,09% ke 90,68%) dan Test F1-Score sebesar +1,67% (89,04% ke 90,71%).
- Secara keseluruhan, `DistilBERT_Tuned` mengungguli `BiLSTM_Tuned` pada keempat metrik utama (Accuracy +1,49%, Precision +1,82%, Recall +1,06%, F1-Score +1,44%) dengan jumlah false positive turun dari 1.141 menjadi 951 serta false negative turun dari 991 menjadi 887.
- Keunggulan tersebut berasal dari mekanisme self-attention dan representasi kontekstual pre-trained pada DistilBERT yang lebih mampu memahami negasi, kalimat panjang, dan nuansa ulasan game dibanding model berbasis rekurensi yang dilatih dari nol.

Grafik evaluasi yang tersimpan di folder `outputs/figures/`:
- `tahap1_distribusi_dataset.png`
- `tahap2_distribusi_panjang_dan_split.png`
- `lstm_training_curves.png`
- `lstm_confusion_matrix.png`
- `distilbert_training_curves.png`
- `distilbert_confusion_matrix.png`
- `perbandingan_model.png`

## Tautan Demo Langsung

- **Repositori GitHub**: https://github.com/Xwafcode/UAP_RekomendasiGameSteam
- **Model DistilBERT (Hugging Face Hub)**: https://huggingface.co/theworldisugly/steam-review-distilbert
- **Demo**: https://retrieve-breaks-cognitive-basketball.trycloudflare.com/ (berjalan melalui Google Colab dan Cloudflare Tunnel selama sesi Colab aktif)

### Hasil Uji Deployment Gratis dan Analisis Kebutuhan RAM
1. **Pengukuran memori lokal (Flask + seluruh model dimuat)**:
   - RSS awal proses Python: **18,1 MB**
   - RSS kondisi idle setelah memuat `BiLSTM_Tuned`, `DistilBERT_Tuned`, indeks rekomendasi, model LSA Semantris Blocks, dan statistik game: **603,0 MB** (akan meningkat saat memproses perturbasi LIME).
2. **Hasil uji Render Free Tier (512 MB RAM)**:
   - **Tidak mencukupi** karena kebutuhan RAM idle saja sudah 603,0 MB sehingga berisiko tinggi mengalami *out-of-memory* (OOM) saat startup.
3. **Hasil uji Hugging Face Spaces (Docker, `cpu-basic`)**:
   - Bobot model `distilbert_best` **berhasil diunggah** ke https://huggingface.co/theworldisugly/steam-review-distilbert.
   - Saat pembuatan Space Docker diuji melalui API Hugging Face Hub, server mengembalikan status **`402 Payment Required`** dengan pesan bahwa hosting Gradio dan Docker Spaces pada `cpu-basic` saat ini memerlukan langganan **Hugging Face PRO**, sementara akun gratis hanya menyediakan *Static Spaces* (tanpa backend Python/Flask).
4. **Alternatif yang dapat digunakan**:
   - **Google Colab + Cloudflare Tunnel (gratis, sudah disiapkan)**: buka notebook `colab_deploy.ipynb` di Google Colab (bisa memakai GPU T4 atau CPU dengan RAM sekitar 12 GB), unggah `models/lstm_best.pt` saat diminta, lalu jalankan sel server untuk memperoleh tautan publik `https://...trycloudflare.com` tanpa perlu akun Cloudflare atau ngrok.
   - **VPS / Cloud berbayar terjangkau (RAM minimal 2 GB)**: seperti Railway, Fly.io, atau Hugging Face PRO menggunakan berkas `Dockerfile` yang sudah tersedia.
   - **Mode ringan untuk hosting 512 MB**: hanya memuat model `BiLSTM_Tuned` (bobot ~17,2 MB) pada server Flask tanpa memuat DistilBERT secara lokal, atau memindahkan inferensi DistilBERT ke layanan API eksternal.

### Ringkasan Langkah Deploy Docker (Jika Menggunakan Akun PRO / VPS / Railway)
1. Bobot `distilbert_best` sudah tersedia di https://huggingface.co/theworldisugly/steam-review-distilbert.
2. Siapkan kontainer menggunakan berkas `Dockerfile` dan `requirements.txt` di repositori ini.
3. Pastikan berkas `models/lstm_best.pt` tersedia di dalam folder `models/` pada server.
4. Atur variabel lingkungan `DISTILBERT_MODEL_ID=theworldisugly/steam-review-distilbert`.
5. Jalankan kontainer pada port `7860` (atau sesuai variabel `PORT`).
