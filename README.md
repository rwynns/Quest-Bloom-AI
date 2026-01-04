# 🎓 QuestifyEdu - Bloom's Taxonomy Question Generator

<p align="center">
  <img src="https://img.shields.io/badge/Model-T5--base-blue" alt="Model">
  <img src="https://img.shields.io/badge/Version-V8-green" alt="Version">
  <img src="https://img.shields.io/badge/Language-Indonesian-red" alt="Language">
  <img src="https://img.shields.io/badge/Parameters-244M-orange" alt="Parameters">
  <img src="https://img.shields.io/badge/Accuracy-100%25-brightgreen" alt="Accuracy">
</p>

## 🎯 Tentang Project

**QuestifyEdu** adalah sistem AI yang secara otomatis menghasilkan pertanyaan berkualitas tinggi berdasarkan teks yang diberikan. Model ini dirancang khusus untuk mendukung pendidikan di Indonesia dengan mengimplementasikan **Bloom's Taxonomy** (C1-C6).

### Fitur Utama

- ✅ Generate pertanyaan untuk semua level Bloom's Taxonomy (C1-C6)
- ✅ 100% akurasi dalam pencocokan level kognitif
- ✅ Bahasa Indonesia native
- ✅ API ready untuk integrasi
- ✅ Demo UI langsung pakai

## 📊 Bloom's Taxonomy Levels

| Level  | Nama         | Contoh Output                           |
| ------ | ------------ | --------------------------------------- |
| **C1** | Mengingat    | "Kapan Indonesia merdeka?"              |
| **C2** | Memahami     | "Jelaskan proses fotosintesis!"         |
| **C3** | Menerapkan   | "Gunakan rumus ini untuk menghitung..." |
| **C4** | Menganalisis | "Analisis hubungan antara..."           |
| **C5** | Mengevaluasi | "Nilai efektivitas pendekatan ini!"     |
| **C6** | Mencipta     | "Rancang sebuah program untuk..."       |

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/QuestifyEdu.git
cd QuestifyEdu
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Model

```bash
# Download dari Hugging Face
# Model akan tersedia di: models/questify-difficulty-aware-qg-v8/
```

### 4. Run API Server

```bash
python api_server.py
```

### 5. Buka Demo

Buka `demo.html` di browser, atau akses API di `http://localhost:5000/docs`

## 📁 Struktur Project

```
QuestifyEdu/
├── README.md               # Dokumentasi
├── requirements.txt        # Dependencies
├── api_server.py          # FastAPI server
├── demo.html              # Demo UI
├── data/
│   └── training_config.json
├── notebooks/
│   └── 03_training_difficulty_aware.ipynb
└── scripts/
    └── evaluate_v8_honest.py
```

## 🔧 API Usage

### Generate Question

```bash
curl -X POST http://localhost:5000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "context": "Indonesia merdeka pada 17 Agustus 1945.",
    "level": "c1"
  }'
```

### Response

```json
{
  "question": "Kapan Indonesia merdeka?",
  "level": "C1",
  "level_name": "Mengingat (Remembering)",
  "model_version": "v8"
}
```

## 🧠 Model Details

| Aspect        | Detail                                 |
| ------------- | -------------------------------------- |
| Base Model    | T5 (Text-to-Text Transfer Transformer) |
| Variant       | muchad/idt5-qa-qg                      |
| Parameters    | 244,312,320 (~244M)                    |
| Architecture  | Encoder-Decoder Transformer            |
| Training Data | 4,800 samples (balanced)               |
| Accuracy      | 100% level matching                    |

## 📈 Performance

| Level | Accuracy |
| ----- | -------- |
| C1    | 100% ✅  |
| C2    | 100% ✅  |
| C3    | 100% ✅  |
| C4    | 100% ✅  |
| C5    | 100% ✅  |
| C6    | 100% ✅  |

## 🛠️ Tech Stack

- **Deep Learning**: PyTorch
- **NLP**: Hugging Face Transformers
- **API**: FastAPI + Uvicorn
- **Frontend**: HTML + CSS + JavaScript

## 📚 Documentation

Untuk dokumentasi lengkap (teknis & non-teknis), lihat [MODEL_DOCUMENTATION.md](MODEL_DOCUMENTATION.md)

## 📜 License

This project is licensed under the MIT License.

## 🙏 Credits

- Base Model: [muchad/idt5-qa-qg](https://huggingface.co/muchad/idt5-qa-qg)
- Framework: Hugging Face Transformers
- Bloom's Taxonomy: Benjamin Bloom (1956)

---

<p align="center">
  Made with ❤️ for Indonesian Education
</p>
