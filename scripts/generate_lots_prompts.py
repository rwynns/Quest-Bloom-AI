# -*- coding: utf-8 -*-
"""
Generate prompts specifically for C1, C2, C3, C4 (LOTS & Mid-level) - 50 per batch
"""
import json
import sys
import io
import random

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def smart_truncate(text, max_length=500):
    """Truncate text at sentence boundary."""
    if len(text) <= max_length:
        return text
    
    truncated = text[:max_length]
    last_period = truncated.rfind('.')
    last_exclaim = truncated.rfind('!')
    last_question = truncated.rfind('?')
    last_sentence_end = max(last_period, last_exclaim, last_question)
    
    if last_sentence_end > max_length * 0.4:
        return text[:last_sentence_end + 1].strip()
    
    last_space = truncated.rfind(' ')
    if last_space > max_length * 0.7:
        return text[:last_space].strip() + "..."
    
    return truncated.strip() + "..."

# Specific definitions for each level
LEVEL_DEFINITIONS = {
    "C1": {
        "name": "Mengingat (Remembering)",
        "description": "Mengambil kembali pengetahuan faktual dari memori. Pertanyaan harus bisa dijawab LANGSUNG dari teks tanpa perlu berpikir.",
        "kata_kerja": "Sebutkan, Apa, Siapa, Kapan, Di mana, Tuliskan, Identifikasi, Daftarkan",
        "contoh_pola": [
            "Sebutkan... yang terdapat dalam teks!",
            "Apa nama... yang disebutkan?",
            "Siapa yang...?",
            "Kapan peristiwa... terjadi?",
            "Di mana lokasi...?",
        ],
        "larangan": "JANGAN gunakan kata 'mengapa', 'bagaimana', 'jelaskan', atau 'analisis'. Pertanyaan harus FAKTA LANGSUNG."
    },
    "C2": {
        "name": "Memahami (Understanding)",
        "description": "Membangun makna dari informasi; menjelaskan dengan kata-kata sendiri, memberi contoh, merangkum.",
        "kata_kerja": "Jelaskan, Uraikan, Ringkas, Deskripsikan, Parafrasakan, Beri contoh",
        "contoh_pola": [
            "Jelaskan dengan kata-kata Anda sendiri tentang...",
            "Uraikan proses... yang disebutkan dalam teks!",
            "Ringkas isi paragraf tentang...",
            "Berikan contoh dari... yang disebutkan!",
            "Deskripsikan karakteristik...",
        ],
        "larangan": "JANGAN minta analisis mendalam atau evaluasi. Fokus pada PEMAHAMAN dan PENJELASAN ULANG."
    },
    "C3": {
        "name": "Menerapkan (Applying)",
        "description": "Menggunakan informasi dalam situasi baru atau berbeda; menghitung, mendemonstrasikan, menggunakan prosedur.",
        "kata_kerja": "Terapkan, Gunakan, Hitung, Demonstrasikan, Selesaikan, Implementasikan",
        "contoh_pola": [
            "Bagaimana cara menerapkan... dalam situasi...?",
            "Gunakan informasi tentang... untuk menyelesaikan...!",
            "Jika... maka bagaimana Anda akan menggunakan...?",
            "Terapkan konsep... untuk kasus berikut:...",
            "Demonstrasikan langkah-langkah...",
        ],
        "larangan": "JANGAN minta evaluasi atau penciptaan. Fokus pada PENGGUNAAN/PENERAPAN informasi."
    },
    "C4": {
        "name": "Menganalisis (Analyzing)",
        "description": "Memecah informasi menjadi bagian-bagian; menemukan hubungan sebab-akibat, membandingkan, mengidentifikasi motif.",
        "kata_kerja": "Analisis, Bandingkan, Bedakan, Identifikasi penyebab, Temukan hubungan, Mengapa",
        "contoh_pola": [
            "Analisis hubungan antara... dan...!",
            "Bandingkan... dengan... berdasarkan...!",
            "Apa penyebab utama dari... menurut teks?",
            "Identifikasi faktor-faktor yang mempengaruhi...!",
            "Mengapa... terjadi? Temukan bukti dari teks!",
        ],
        "larangan": "JANGAN minta penilaian/evaluasi atau penciptaan baru. Fokus pada PEMECAHAN dan HUBUNGAN."
    }
}

def get_level_definition(level):
    """Generate definition text for a specific level"""
    info = LEVEL_DEFINITIONS[level]
    text = f"""Level {level} ({info['name']}):

DEFINISI: {info['description']}

KATA KERJA yang WAJIB digunakan: {info['kata_kerja']}

CONTOH POLA PERTANYAAN:
"""
    for pola in info['contoh_pola']:
        text += f"  • {pola}\n"
    
    text += f"\n⚠️ LARANGAN: {info['larangan']}"
    return text

def generate_lots_prompts():
    # Load training data
    with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Shuffle contexts
    random.seed(456)  # Different seed
    all_contexts = data.copy()
    random.shuffle(all_contexts)
    
    batch_size = 50
    samples_per_level = 350  # 350 per level = 1400 total
    batches_per_level = samples_per_level // batch_size  # 7 batches each
    
    print("="*70)
    print("GENERATING LOTS/MID-LEVEL (C1, C2, C3, C4) PROMPTS")
    print("="*70)
    print(f"  Batch size: {batch_size} contexts per batch")
    print(f"  Per level: {batches_per_level} batches ({batches_per_level * batch_size} questions)")
    print(f"  Total: {4 * batches_per_level * batch_size} questions")
    print("="*70)
    
    context_idx = 0
    
    for level in ["C1", "C2", "C3", "C4"]:
        print(f"\n[{level}] Generating {batches_per_level} batches...")
        level_def = get_level_definition(level)
        
        for batch_num in range(batches_per_level):
            samples = all_contexts[context_idx:context_idx + batch_size]
            context_idx += batch_size
            
            if len(samples) < batch_size:
                context_idx = 0
                random.shuffle(all_contexts)
                samples = all_contexts[:batch_size]
                context_idx = batch_size
            
            prompt = f"""Saya sedang membuat dataset Question Generation untuk pendidikan Indonesia.
Tolong buatkan pertanyaan KHUSUS level {level} untuk setiap context di bawah ini.

{level_def}

PENTING - BACA BAIK-BAIK:
1. Pertanyaan HARUS sesuai dengan level {level}, JANGAN level lain!
2. Gunakan KATA KERJA yang sesuai dengan level {level}
3. Untuk {level}, {'jawaban harus bisa ditemukan LANGSUNG di teks' if level == 'C1' else 'pertanyaan harus sesuai definisi di atas'}
4. Gunakan Bahasa Indonesia yang natural dan formal

CONTEXTS (Buatkan 1 pertanyaan {level} untuk masing-masing):

"""
            
            for i, sample in enumerate(samples, 1):
                raw_ctx = sample.get('context', sample.get('input_text', ''))
                ctx = smart_truncate(raw_ctx, max_length=450)
                prompt += f"{i}. {ctx}\n\n"
            
            prompt += f"""FORMAT OUTPUT (JSON Array):
[
  {{"context_id": 1, "question": "..."}},
  {{"context_id": 2, "question": "..."}},
  ...
]

INGAT: Semua pertanyaan HARUS level {level} ({LEVEL_DEFINITIONS[level]['name']})!
Pastikan menggunakan kata kerja: {LEVEL_DEFINITIONS[level]['kata_kerja']}
"""
            
            filename = f'prompts/batch_v7_{level.lower()}_{batch_num+1}.txt'
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(prompt)
            
            print(f"  Created: {filename}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total batches: {4 * batches_per_level}")
    print(f"Total questions: {4 * batches_per_level * batch_size}")
    print("\nFiles created:")
    print("  C1: batch_v7_c1_1.txt ... batch_v7_c1_7.txt (350 questions)")
    print("  C2: batch_v7_c2_1.txt ... batch_v7_c2_7.txt (350 questions)")
    print("  C3: batch_v7_c3_1.txt ... batch_v7_c3_7.txt (350 questions)")
    print("  C4: batch_v7_c4_1.txt ... batch_v7_c4_7.txt (350 questions)")
    print("\nAfter getting responses, save them to:")
    print("  prompts/response_batch_v7_cX_N.json")

if __name__ == "__main__":
    generate_lots_prompts()
