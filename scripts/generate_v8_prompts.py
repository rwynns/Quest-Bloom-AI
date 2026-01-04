# -*- coding: utf-8 -*-
"""
Generate V8 Prompts - Highly Specific for Each Bloom's Level
Target: 800 per level (need 450 additional per level = 2,700 total)
"""
import json
import sys
import io
import random

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def smart_truncate(text, max_length=450):
    """Truncate text at sentence boundary."""
    if len(text) <= max_length:
        return text
    truncated = text[:max_length]
    last_end = max(truncated.rfind('.'), truncated.rfind('!'), truncated.rfind('?'))
    if last_end > max_length * 0.4:
        return text[:last_end + 1].strip()
    last_space = truncated.rfind(' ')
    if last_space > max_length * 0.7:
        return text[:last_space].strip() + "..."
    return truncated.strip() + "..."

# HIGHLY SPECIFIC definitions to prevent level confusion
LEVEL_SPECS = {
    "C1": {
        "name": "Mengingat (Remembering)",
        "focus": "FAKTA LANGSUNG yang ada di teks - jawaban harus bisa di-copy paste dari teks",
        "instruction": """
KRITERIA KETAT LEVEL C1:
- Pertanyaan hanya meminta FAKTA yang EKSPLISIT ada di teks
- Jawaban harus bisa ditemukan dengan COPY-PASTE langsung dari teks
- TIDAK boleh meminta penjelasan, analisis, atau pendapat
- Gunakan kata tanya: Apa, Siapa, Kapan, Di mana, Berapa, Sebutkan

CONTOH BENAR C1:
✓ "Kapan Proklamasi Kemerdekaan dikumandangkan?"
✓ "Siapa yang membacakan teks proklamasi?"
✓ "Di mana lokasi pembacaan proklamasi?"
✓ "Sebutkan nama-nama yang disebutkan dalam teks!"

CONTOH SALAH (JANGAN BUAT):
✗ "Jelaskan tentang..."
✗ "Mengapa..."
✗ "Bagaimana pengaruh..."
✗ "Menurut Anda..."
""",
        "kata_kerja_wajib": ["Sebutkan", "Apa", "Siapa", "Kapan", "Di mana", "Berapa", "Tuliskan nama"],
        "kata_kerja_terlarang": ["Jelaskan", "Uraikan", "Mengapa", "Bagaimana", "Analisis", "Bandingkan", "Nilai", "Menurut", "Rancang"]
    },
    
    "C2": {
        "name": "Memahami (Understanding)",
        "focus": "MENJELASKAN ULANG dengan kata-kata sendiri - parafrase, meringkas, memberi contoh",
        "instruction": """
KRITERIA KETAT LEVEL C2:
- Pertanyaan meminta siswa MENJELASKAN ULANG informasi dari teks
- Fokus pada PEMAHAMAN, bukan analisis atau evaluasi
- Bisa meminta contoh atau perbandingan SEDERHANA
- Gunakan kata kerja: Jelaskan, Uraikan, Ringkas, Deskripsikan, Beri contoh

CONTOH BENAR C2:
✓ "Jelaskan dengan kata-kata Anda sendiri apa yang dimaksud dengan..."
✓ "Uraikan proses... berdasarkan teks!"
✓ "Ringkas isi paragraf tentang..."
✓ "Deskripsikan karakteristik..."

CONTOH SALAH (JANGAN BUAT):
✗ "Sebutkan..." (ini C1)
✗ "Analisis penyebab..." (ini C4)
✗ "Nilai efektivitas..." (ini C5)
✗ "Rancang..." (ini C6)
""",
        "kata_kerja_wajib": ["Jelaskan", "Uraikan", "Ringkas", "Deskripsikan", "Parafrasakan", "Beri contoh"],
        "kata_kerja_terlarang": ["Sebutkan", "Analisis", "Bandingkan kelebihan", "Nilai", "Kritik", "Rancang", "Ciptakan"]
    },
    
    "C3": {
        "name": "Menerapkan (Applying)",
        "focus": "MENGGUNAKAN informasi untuk situasi BARU atau menyelesaikan masalah",
        "instruction": """
KRITERIA KETAT LEVEL C3:
- Pertanyaan meminta siswa MENGGUNAKAN pengetahuan untuk situasi baru
- Ada unsur PENERAPAN PRAKTIS atau pemecahan masalah
- Bisa berupa skenario "Jika... maka..."
- Gunakan kata kerja: Terapkan, Gunakan, Hitung, Demonstrasikan, Selesaikan

CONTOH BENAR C3:
✓ "Gunakan informasi tentang... untuk menjelaskan bagaimana..."
✓ "Terapkan konsep... pada situasi berikut:..."
✓ "Jika Anda menghadapi..., bagaimana Anda akan menggunakan...?"
✓ "Hitung... berdasarkan data yang diberikan!"

CONTOH SALAH (JANGAN BUAT):
✗ "Sebutkan..." (ini C1)
✗ "Jelaskan apa yang dimaksud..." (ini C2)
✗ "Analisis hubungan..." (ini C4)
✗ "Nilai apakah..." (ini C5)
""",
        "kata_kerja_wajib": ["Gunakan", "Terapkan", "Hitung", "Demonstrasikan", "Selesaikan", "Jika"],
        "kata_kerja_terlarang": ["Sebutkan", "Apa nama", "Analisis hubungan", "Bandingkan kelebihan", "Nilai", "Rancang"]
    },
    
    "C4": {
        "name": "Menganalisis (Analyzing)",
        "focus": "MEMECAH informasi - mencari HUBUNGAN, PENYEBAB, POLA, dan BUKTI",
        "instruction": """
KRITERIA KETAT LEVEL C4:
- Pertanyaan meminta siswa MENGANALISIS komponen, hubungan, atau struktur
- Fokus pada MENGAPA sesuatu terjadi dan BAGAIMANA hal-hal saling berhubungan
- Meminta siswa menemukan POLA, PENYEBAB, atau BUKTI
- Gunakan kata kerja: Analisis, Bandingkan, Identifikasi penyebab, Temukan hubungan

CONTOH BENAR C4:
✓ "Analisis hubungan antara... dan... berdasarkan teks!"
✓ "Identifikasi faktor-faktor yang menyebabkan..."
✓ "Bandingkan karakteristik... dengan... dalam teks!"
✓ "Mengapa... terjadi? Temukan bukti dari teks!"

CONTOH SALAH (JANGAN BUAT):
✗ "Sebutkan..." (ini C1)
✗ "Jelaskan..." (ini C2)
✗ "Gunakan untuk..." (ini C3)
✗ "Nilai apakah... sudah tepat" (ini C5)
✗ "Rancang..." (ini C6)
""",
        "kata_kerja_wajib": ["Analisis", "Bandingkan", "Identifikasi penyebab", "Temukan hubungan", "Mengapa", "Faktor"],
        "kata_kerja_terlarang": ["Sebutkan", "Jelaskan dengan kata-kata", "Gunakan untuk", "Nilai apakah", "Menurut Anda apakah tepat", "Rancang", "Ciptakan"]
    },
    
    "C5": {
        "name": "Mengevaluasi (Evaluating)",
        "focus": "MENILAI dan MEMBERIKAN PENDAPAT berdasarkan kriteria - justifikasi keputusan",
        "instruction": """
KRITERIA KETAT LEVEL C5:
- Pertanyaan meminta siswa MENILAI, MENGKRITISI, atau MEMBERIKAN PENDAPAT
- Harus ada unsur PENILAIAN KRITIS dengan JUSTIFIKASI
- Fokus pada EFEKTIVITAS, KEBENARAN, atau KELAYAKAN
- Gunakan kata kerja: Nilai, Kritik, Evaluasi, Justifikasi, Rekomendasikan

CONTOH BENAR C5:
✓ "Menurut Anda, apakah keputusan... sudah tepat? Berikan justifikasi!"
✓ "Nilai efektivitas... berdasarkan kriteria..."
✓ "Kritik pendekatan... yang disebutkan dalam teks!"
✓ "Rekomendasikan solusi terbaik untuk... dan jelaskan alasannya!"

CONTOH SALAH (JANGAN BUAT):
✗ "Sebutkan..." (ini C1)
✗ "Jelaskan..." (ini C2)
✗ "Analisis hubungan..." (ini C4)
✗ "Rancang program..." (ini C6)
""",
        "kata_kerja_wajib": ["Nilai", "Kritik", "Evaluasi", "Justifikasi", "Rekomendasikan", "Menurut Anda apakah"],
        "kata_kerja_terlarang": ["Sebutkan", "Jelaskan apa", "Gunakan", "Analisis hubungan", "Rancang", "Ciptakan", "Desain"]
    },
    
    "C6": {
        "name": "Mencipta (Creating)",
        "focus": "MEMBUAT sesuatu BARU - merancang, mendesain, merencanakan, menyusun",
        "instruction": """
KRITERIA KETAT LEVEL C6:
- Pertanyaan meminta siswa MEMBUAT atau MERANCANG sesuatu yang BARU
- Harus ada unsur KREATIVITAS dan PRODUK BARU
- Fokus pada DESAIN, RENCANA, atau FORMULASI baru
- Gunakan kata kerja: Rancang, Desain, Ciptakan, Buat, Rencanakan, Susun

CONTOH BENAR C6:
✓ "Rancang sebuah program/strategi... berdasarkan informasi di atas!"
✓ "Desain solusi alternatif untuk mengatasi..."
✓ "Ciptakan skenario baru jika... berbeda!"
✓ "Susun rencana implementasi untuk..."

CONTOH SALAH (JANGAN BUAT):
✗ "Sebutkan..." (ini C1)
✗ "Jelaskan..." (ini C2)
✗ "Gunakan..." (ini C3)
✗ "Analisis..." (ini C4)
✗ "Nilai apakah..." (ini C5)
""",
        "kata_kerja_wajib": ["Rancang", "Desain", "Ciptakan", "Buat", "Rencanakan", "Susun", "Formulasikan"],
        "kata_kerja_terlarang": ["Sebutkan", "Jelaskan", "Gunakan untuk menjelaskan", "Analisis", "Nilai", "Kritik"]
    }
}

def generate_v8_prompts():
    # Load training data
    with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Shuffle with new seed for fresh contexts
    random.seed(789)
    all_contexts = data.copy()
    random.shuffle(all_contexts)
    
    batch_size = 50
    samples_per_level = 450  # To reach 800 total (350 existing + 450 new)
    batches_per_level = samples_per_level // batch_size  # 9 batches each
    
    print("="*70)
    print("GENERATING V8 PROMPTS (Additional 450 per level)")
    print("="*70)
    print(f"  Batch size: {batch_size}")
    print(f"  Per level: {batches_per_level} batches = {batches_per_level * batch_size} questions")
    print(f"  Total new: {6 * batches_per_level * batch_size} questions")
    print("="*70)
    
    context_idx = 0
    
    for level in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        print(f"\n[{level}] Generating {batches_per_level} batches...")
        spec = LEVEL_SPECS[level]
        
        for batch_num in range(batches_per_level):
            samples = all_contexts[context_idx:context_idx + batch_size]
            context_idx += batch_size
            
            if len(samples) < batch_size:
                context_idx = 0
                random.shuffle(all_contexts)
                samples = all_contexts[:batch_size]
                context_idx = batch_size
            
            prompt = f"""Saya membuat dataset Question Generation untuk pendidikan Indonesia.
Tolong buatkan TEPAT 1 pertanyaan level {level} untuk SETIAP context.

=== LEVEL {level}: {spec['name']} ===
FOKUS: {spec['focus']}

{spec['instruction']}

KATA KERJA YANG WAJIB DIGUNAKAN (pilih salah satu):
{', '.join(spec['kata_kerja_wajib'])}

KATA KERJA YANG DILARANG (JANGAN gunakan sama sekali):
{', '.join(spec['kata_kerja_terlarang'])}

=== CONTEXTS ===

"""
            
            for i, sample in enumerate(samples, 1):
                raw_ctx = sample.get('context', sample.get('input_text', ''))
                ctx = smart_truncate(raw_ctx, max_length=400)
                prompt += f"{i}. {ctx}\n\n"
            
            prompt += f"""=== FORMAT OUTPUT ===
[
  {{"context_id": 1, "question": "..."}},
  {{"context_id": 2, "question": "..."}},
  ...hingga context_id 50
]

REMINDER PENTING:
- Semua pertanyaan HARUS level {level}
- WAJIB gunakan kata kerja: {', '.join(spec['kata_kerja_wajib'][:3])}
- DILARANG gunakan kata kerja level lain
- Generate untuk SEMUA 50 context!
"""
            
            filename = f'prompts/batch_v8_{level.lower()}_{batch_num+1}.txt'
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(prompt)
            
            print(f"  Created: {filename}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total batches: {6 * batches_per_level}")
    print(f"Total questions: {6 * batches_per_level * batch_size}")
    print("\nFiles per level:")
    for level in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        print(f"  {level}: batch_v8_{level.lower()}_1.txt ... batch_v8_{level.lower()}_{batches_per_level}.txt")
    print("\nSave responses to: prompts/response_batch_v8_cX_N.json")

if __name__ == "__main__":
    generate_v8_prompts()
