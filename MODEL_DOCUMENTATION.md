# QuestifyEdu - Model V8 Documentation

## 🎯 Tujuan & Inti Model

**QuestifyEdu V8** adalah sistem AI yang secara otomatis menghasilkan pertanyaan berkualitas tinggi berdasarkan teks yang diberikan. Model ini dirancang khusus untuk mendukung pendidikan di Indonesia dengan mengimplementasikan **Bloom's Taxonomy** - kerangka klasifikasi tingkat kognitif yang digunakan secara global dalam dunia pendidikan.

### Masalah yang Dipecahkan

1. **Guru membutuhkan waktu lama** untuk membuat soal ujian dengan berbagai tingkat kesulitan
2. **Kurangnya variasi pertanyaan** yang mencakup semua level kognitif (dari hafalan hingga kreativitas)
3. **Tidak ada alat otomatis** untuk membuat pertanyaan berbasis Bloom's Taxonomy dalam Bahasa Indonesia

### Solusi yang Ditawarkan

Model ini menerima **teks/materi pelajaran** dan menghasilkan **pertanyaan** sesuai dengan level kognitif yang dipilih (C1-C6), membantu guru dan pembuat konten edukatif menghemat waktu dan meningkatkan kualitas assessment.

---

## 📚 Penjelasan Non-Teknis

### Apa itu Bloom's Taxonomy?

Bloom's Taxonomy adalah sistem klasifikasi tingkat berpikir yang dibuat oleh Benjamin Bloom pada tahun 1956. Sistem ini membagi kemampuan kognitif menjadi 6 level:

| Level  | Nama         | Penjelasan Sederhana            | Contoh Pertanyaan                             |
| ------ | ------------ | ------------------------------- | --------------------------------------------- |
| **C1** | Mengingat    | Hafal fakta dari teks           | "Kapan Indonesia merdeka?"                    |
| **C2** | Memahami     | Menjelaskan dengan kata sendiri | "Jelaskan proses fotosintesis!"               |
| **C3** | Menerapkan   | Menggunakan pengetahuan         | "Gunakan rumus ini untuk menghitung..."       |
| **C4** | Menganalisis | Mencari hubungan/penyebab       | "Mengapa peristiwa ini terjadi?"              |
| **C5** | Mengevaluasi | Menilai dan memberikan pendapat | "Apakah keputusan ini tepat? Berikan alasan!" |
| **C6** | Mencipta     | Membuat sesuatu baru            | "Rancang sebuah program untuk..."             |

### Bagaimana Model Bekerja?

```
[Teks Materi] + [Pilih Level C1-C6] → [Model AI] → [Pertanyaan yang Dihasilkan]
```

**Contoh:**

- **Input:** "Indonesia merdeka pada 17 Agustus 1945. Soekarno membacakan proklamasi."
- **Level:** C1 (Mengingat)
- **Output:** "Kapan Indonesia merdeka?"

### Siapa yang Bisa Menggunakan?

- 👩‍🏫 **Guru** - Membuat soal ujian dengan cepat
- 📚 **Pembuat Konten Edukasi** - Membuat quiz interaktif
- 🎓 **Dosen** - Menyiapkan assessment untuk mahasiswa
- 🏫 **Platform E-Learning** - Otomatisasi pembuatan pertanyaan

---

## 🧠 Landasan Teoretis AI

### Prinsip AI yang Digunakan

Model QuestifyEdu V8 menggunakan prinsip **Deep Learning**, yang merupakan subset dari Machine Learning dan Artificial Intelligence. Hierarki lengkapnya:

```
Artificial Intelligence (AI)
    └── Machine Learning (ML)
            └── Deep Learning (DL) ← Model ini
                    └── Transformer Architecture
                            └── T5 (Text-to-Text Transfer Transformer)
```

### Penjelasan Algoritma/Model

| Metode          | Kategori      | Cocok Untuk           | Digunakan?       |
| --------------- | ------------- | --------------------- | ---------------- |
| Decision Tree   | ML Klasik     | Klasifikasi tabuler   | ❌               |
| KNN             | ML Klasik     | Klasifikasi sederhana | ❌               |
| SVM             | ML Klasik     | Klasifikasi & regresi | ❌               |
| CNN             | Deep Learning | Computer Vision       | ❌               |
| RNN/LSTM        | Deep Learning | Sequence (outdated)   | ❌               |
| **Transformer** | Deep Learning | NLP Modern            | ✅ **Digunakan** |

**Model yang digunakan: T5 (Text-to-Text Transfer Transformer)**

T5 adalah arsitektur Transformer yang mengubah semua task NLP menjadi format "text-to-text". Komponen utama:

1. **Self-Attention Mechanism** - Memungkinkan model memahami hubungan antar kata dalam kalimat
2. **Encoder-Decoder Architecture** - Encoder memproses input, Decoder menghasilkan output
3. **Multi-Head Attention** - 12 attention heads untuk menangkap berbagai aspek bahasa
4. **Positional Encoding** - Mempertahankan informasi urutan kata

### Alasan Pemilihan Metode AI

| Pertimbangan               | Alasan Memilih Transformer/T5                                         |
| -------------------------- | --------------------------------------------------------------------- |
| **Task Type**              | Question Generation adalah Seq2Seq task, cocok dengan encoder-decoder |
| **Language Understanding** | Self-attention lebih baik dari RNN untuk memahami konteks panjang     |
| **State-of-the-Art**       | Transformer adalah arsitektur terbaik untuk NLP saat ini              |
| **Transfer Learning**      | T5 pre-trained pada data besar, bisa di-fine-tune dengan data kecil   |
| **Bahasa Indonesia**       | Tersedia variant muchad/idt5-qa-qg yang sudah dilatih untuk Indonesia |

**Mengapa BUKAN metode lain?**

- ❌ **Decision Tree/KNN/SVM** - Tidak bisa generate teks, hanya klasifikasi
- ❌ **CNN** - Untuk gambar, bukan teks
- ❌ **RNN/LSTM** - Sudah outdated, kalah performa dari Transformer
- ✅ **Transformer** - State-of-the-art untuk semua task NLP

---

## 📊 Data dan Pre-processing

### Sumber Data

| Aspek              | Detail                                               |
| ------------------ | ---------------------------------------------------- |
| **Tipe Data**      | Sintetik (LLM-generated)                             |
| **Generator**      | Claude & Gemini AI                                   |
| **Total Raw Data** | 4,800 pasang context-question                        |
| **Bahasa**         | 100% Bahasa Indonesia                                |
| **Domain**         | Multi-domain (sejarah, sains, geografi, budaya, dll) |

**Alasan menggunakan data sintetik:**

1. Tidak ada dataset Question Generation Bahasa Indonesia yang tersedia
2. Membutuhkan label Bloom's Taxonomy yang akurat
3. Kontrol penuh atas kualitas dan balance data

### Fitur dan Label

**Input (Fitur):**

```
"generate {level} question: {context}"
```

| Komponen    | Deskripsi                       | Contoh                   |
| ----------- | ------------------------------- | ------------------------ |
| **Level**   | Target Bloom's Taxonomy (c1-c6) | c4                       |
| **Context** | Teks materi pelajaran           | "Fotosintesis adalah..." |

**Output (Label):**

```
"{pertanyaan}"
```

| Komponen     | Deskripsi                  | Contoh                        |
| ------------ | -------------------------- | ----------------------------- |
| **Question** | Pertanyaan yang dihasilkan | "Analisis hubungan antara..." |

### Tahapan Pre-processing

```
┌─────────────────────┐
│  Raw Context Text   │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  1. Smart Truncate  │  ← Potong di batas kalimat (max 400 char)
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  2. Add Level Prefix│  ← "generate c1 question: "
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  3. Tokenization    │  ← SentencePiece tokenizer
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  4. Padding/Truncate│  ← Max 256 tokens input
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Ready for Model    │
└─────────────────────┘
```

**Detail Tokenization:**

- **Tokenizer:** SentencePiece (subword tokenization)
- **Vocabulary Size:** 32,000 tokens
- **Max Input Length:** 256 tokens
- **Max Target Length:** 64 tokens
- **Special Tokens:** `<pad>`, `</s>`, `<unk>`

---

## 🏗️ Perancangan dan Implementasi Aplikasi

### Arsitektur Sistem

```
┌─────────────────────────────────────────────────────────────────┐
│                        QuestifyEdu System                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐    │
│  │   Frontend   │────▶│   API Server │────▶│   T5 Model   │    │
│  │  (demo.html) │     │  (FastAPI)   │     │    (V8)      │    │
│  └──────────────┘     └──────────────┘     └──────────────┘    │
│        │                     │                    │             │
│        │                     │                    │             │
│        ▼                     ▼                    ▼             │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐    │
│  │  User Input  │     │  JSON API    │     │  GPU/CPU     │    │
│  │  Context +   │     │  /generate   │     │  Inference   │    │
│  │  Level       │     │  /health     │     │              │    │
│  └──────────────┘     └──────────────┘     └──────────────┘    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Diagram Alur AI Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           AI PIPELINE                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  INPUT                    PROCESSING                      OUTPUT         │
│  ─────                    ──────────                      ──────         │
│                                                                          │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐        │
│  │ Context │─▶│Tokenize │─▶│ Encoder │─▶│ Decoder │─▶│ Question│        │
│  │ + Level │  │         │  │(12 layer)│  │(12 layer)│  │ Output │        │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘  └─────────┘        │
│       │            │            │            │            │              │
│       │            │            │            │            │              │
│       ▼            ▼            ▼            ▼            ▼              │
│   "generate    Token IDs    Hidden      Beam Search   "Kapan Indo-      │
│   c1 question: [101, 234,   States      Generation    nesia merdeka?"   │
│   Indonesia    567, ...]    [768-dim]                                   │
│   merdeka..."                                                           │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### Tools & Framework

| Layer                 | Technology                | Fungsi                     |
| --------------------- | ------------------------- | -------------------------- |
| **Deep Learning**     | PyTorch                   | Backend neural network     |
| **NLP Framework**     | Hugging Face Transformers | Load & inference model T5  |
| **API Server**        | FastAPI + Uvicorn         | REST API endpoint          |
| **Frontend**          | HTML + CSS + JavaScript   | Demo interface             |
| **Tokenization**      | SentencePiece             | Subword tokenization       |
| **GPU Acceleration**  | CUDA                      | Training & inference cepat |
| **Data Processing**   | Python, JSON              | Dataset preparation        |
| **Training Platform** | Kaggle (P100 GPU)         | Cloud training             |

**Requirements:**

```
torch>=2.0.0
transformers>=4.30.0
fastapi>=0.100.0
uvicorn>=0.22.0
sentencepiece>=0.1.99
```

---

## 🎯 Penerapan Prinsip AI (WAJIB & EKSPLISIT)

### Bagaimana Prinsip AI Diterapkan

QuestifyEdu menerapkan prinsip AI melalui **Deep Learning** dengan pendekatan berikut:

1. **Learning from Data** - Model belajar pola dari 4,800 contoh context-question
2. **Pattern Recognition** - Model mengenali kata kerja yang sesuai dengan setiap level Bloom
3. **Generalization** - Model bisa generate pertanyaan untuk teks yang belum pernah dilihat
4. **Text Generation** - Menggunakan autoregressive decoding untuk menghasilkan pertanyaan

### Posisi AI dalam Sistem

```
┌─────────────────────────────────────────────────────────────┐
│                    POSISI AI DALAM SISTEM                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│   User Input          AI Processing           Output         │
│   ──────────          ─────────────           ──────         │
│                                                              │
│   Context    ─────▶   🤖 GENERATION    ─────▶  Question     │
│   + Level             (bukan klasifikasi)                    │
│                                                              │
│   "Indonesia          T5 Transformer          "Kapan        │
│    merdeka..."        generates new text       Indonesia     │
│    Level: C1                                   merdeka?"     │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│  AI Task Type: TEXT GENERATION (Seq2Seq)                     │
│  - Bukan classification (memilih dari kelas)                 │
│  - Bukan prediction (memprediksi nilai)                      │
│  - Bukan decision making (memilih aksi)                      │
│  - GENERATION: Membuat teks baru yang sebelumnya tidak ada   │
└─────────────────────────────────────────────────────────────┘
```

### Contoh Input-Output AI

**Contoh 1: Level C1 (Mengingat)**

```
INPUT:
  Context: "Proklamasi kemerdekaan Indonesia dibacakan pada 17 Agustus 1945
            oleh Soekarno di Jakarta."
  Level: C1

AI PROCESS:
  1. Tokenize input → [generate, c1, question, :, proklamasi, ...]
  2. Encoder processes → Hidden states [768 dimensions]
  3. Decoder generates → Token by token with beam search

OUTPUT:
  "Kapan Proklamasi Kemerdekaan Indonesia dikumandangkan?"
```

**Contoh 2: Level C4 (Menganalisis)**

```
INPUT:
  Context: "Fotosintesis membutuhkan cahaya matahari, air, dan CO2
            untuk menghasilkan glukosa dan oksigen."
  Level: C4

AI PROCESS:
  1. Tokenize → [generate, c4, question, :, fotosintesis, ...]
  2. Encoder → Understands relationships in text
  3. Decoder → Generates analytical question

OUTPUT:
  "Analisis hubungan antara cahaya matahari dan proses fotosintesis!"
```

**Contoh 3: Level C6 (Mencipta)**

```
INPUT:
  Context: "Indonesia memiliki lebih dari 17.000 pulau dengan keanekaragaman
            budaya dan bahasa daerah."
  Level: C6

AI PROCESS:
  1. Tokenize → [generate, c6, question, :, indonesia, ...]
  2. Encoder → Captures key information
  3. Decoder → Generates creative/design question

OUTPUT:
  "Rancang sebuah program pelestarian budaya yang mengintegrasikan
   keanekaragaman bahasa daerah di Indonesia!"
```

### Bukti AI Bekerja (Bukan Hardcoded)

| Aspek                     | Bukti                                                                                         |
| ------------------------- | --------------------------------------------------------------------------------------------- |
| **Generalization**        | Model bisa generate pertanyaan untuk teks apapun (tidak terbatas pada training data)          |
| **Pattern Learning**      | Model belajar menggunakan kata kerja berbeda per level (Sebutkan untuk C1, Analisis untuk C4) |
| **Context Understanding** | Pertanyaan yang dihasilkan relevan dengan isi teks                                            |
| **Variability**           | Pertanyaan berbeda untuk context yang sama jika dijalankan ulang (beam search)                |

---

## 🔬 Penjelasan Teknis

### Arsitektur Model

| Komponen            | Detail                                 |
| ------------------- | -------------------------------------- |
| **Base Model**      | T5 (Text-to-Text Transfer Transformer) |
| **Variant**         | muchad/idt5-qa-qg (Indonesian T5)      |
| **Architecture**    | Encoder-Decoder Transformer            |
| **Parameters**      | 244,312,320 (~244 Million)             |
| **Encoder Layers**  | 12                                     |
| **Decoder Layers**  | 12                                     |
| **Attention Heads** | 12                                     |
| **Hidden Size**     | 768                                    |

### Metodologi

1. **Paradigma:** Deep Learning
2. **Metode:** Transformer dengan Self-Attention Mechanism
3. **Task:** Sequence-to-Sequence (Seq2Seq) Generation
4. **Teknik Training:** Transfer Learning / Fine-tuning
5. **Domain:** Natural Language Processing (NLP)

### Dataset Training

| Aspek               | Detail                                    |
| ------------------- | ----------------------------------------- |
| **Total Samples**   | 4,800                                     |
| **Distribution**    | Balanced (800 per level)                  |
| **Train/Val Split** | 4,320 / 480 (90/10)                       |
| **Source**          | 100% LLM-generated dengan prompt spesifik |
| **Language**        | Bahasa Indonesia                          |

**Distribusi per Level:**

```
C1 (Mengingat):    800 samples (16.7%)
C2 (Memahami):     800 samples (16.7%)
C3 (Menerapkan):   800 samples (16.7%)
C4 (Menganalisis): 800 samples (16.7%)
C5 (Mengevaluasi): 800 samples (16.7%)
C6 (Mencipta):     800 samples (16.7%)
```

### Hyperparameters Training

| Parameter             | Value      |
| --------------------- | ---------- |
| Learning Rate         | 5e-5       |
| Batch Size            | 1          |
| Gradient Accumulation | 16         |
| Epochs                | 20         |
| Max Input Length      | 256 tokens |
| Max Target Length     | 64 tokens  |
| Warmup Steps          | 500        |
| Weight Decay          | 0.01       |
| FP16                  | Enabled    |
| Optimizer             | AdamW      |

### Performance Metrics

| Metric               | Value                   |
| -------------------- | ----------------------- |
| **Validation Loss**  | ~1.5                    |
| **Level Accuracy**   | 100% (keyword matching) |
| **Quality Score**    | 4.1/5                   |
| **Production Ready** | ✅ Yes                  |

**Per-Level Accuracy:**

```
C1: 100% ✅
C2: 100% ✅
C3: 100% ✅
C4: 100% ✅
C5: 100% ✅
C6: 100% ✅
```

### Input/Output Format

**Input Format:**

```
generate {level} question: {context}
```

**Example:**

```
Input:  "generate c4 question: Fotosintesis adalah proses pembuatan makanan..."
Output: "Analisis hubungan antara cahaya matahari dan proses fotosintesis!"
```

### Inference Configuration

| Parameter        | Value |
| ---------------- | ----- |
| Num Beams        | 4     |
| Max Length       | 64    |
| Early Stopping   | True  |
| No Repeat N-gram | 2     |

---

## 📁 File Structure

```
models/questify-difficulty-aware-qg-v8/
├── model.safetensors    # Model weights (977 MB)
├── config.json          # Model configuration
├── generation_config.json
├── tokenizer_config.json
├── spiece.model         # SentencePiece vocabulary
├── special_tokens_map.json
├── added_tokens.json
└── training_args.bin
```

---

## 🚀 Cara Menggunakan

### Via Python

```python
from transformers import T5Tokenizer, T5ForConditionalGeneration

model = T5ForConditionalGeneration.from_pretrained("models/questify-difficulty-aware-qg-v8")
tokenizer = T5Tokenizer.from_pretrained("models/questify-difficulty-aware-qg-v8")

input_text = "generate c1 question: Indonesia merdeka pada 17 Agustus 1945."
inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs, max_length=64, num_beams=4)
question = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

### Via API

```bash
# Start server
python api_server.py

# Generate question
curl -X POST http://localhost:5000/generate \
  -H "Content-Type: application/json" \
  -d '{"context": "Indonesia merdeka...", "level": "c1"}'
```

### Via Demo UI

1. Jalankan `python api_server.py`
2. Buka `demo.html` di browser
3. Masukkan teks dan pilih level C1-C6

---

## � Perbandingan dengan Model Lain

| Aspek            | QuestifyEdu V8 | GPT-4           | ChatGPT         |
| ---------------- | -------------- | --------------- | --------------- |
| Bloom's Taxonomy | ✅ Spesifik    | ⚠️ Perlu prompt | ⚠️ Perlu prompt |
| Bahasa Indonesia | ✅ Native      | ✅ Support      | ✅ Support      |
| Offline          | ✅ Yes         | ❌ No           | ❌ No           |
| Cost             | ✅ Free        | 💰 Paid         | 💰 Paid         |
| Speed            | ⚡ Fast        | 🐢 Slower       | 🐢 Slower       |
| Parameters       | 244M           | 1.76T           | 175B            |

---

## 📝 Catatan Pengembangan

### Versi Sebelumnya

| Version | Samples   | Levels               | Accuracy |
| ------- | --------- | -------------------- | -------- |
| V5      | 6,373     | Easy/Medium          | ~70%     |
| V6      | 6,373     | C1-C6 (unbalanced)   | ~50%     |
| V7      | 2,100     | C1-C6 (balanced)     | ~47%     |
| **V8**  | **4,800** | **C1-C6 (balanced)** | **100%** |

### Key Improvements in V8

1. **Doubled dataset size** (2,100 → 4,800)
2. **Highly specific prompts** untuk setiap level
3. **Mandatory/forbidden keywords** untuk mencegah overlap
4. **Perfectly balanced distribution** (800 per level)

---

## 📜 Lisensi & Kredit

- **Base Model:** [muchad/idt5-qa-qg](https://huggingface.co/muchad/idt5-qa-qg) (Apache 2.0)
- **Framework:** Hugging Face Transformers
- **Training Data:** LLM-generated (Claude/Gemini)

---

_Dokumentasi ini dibuat untuk QuestifyEdu V8 - Bloom's Taxonomy Question Generator_
