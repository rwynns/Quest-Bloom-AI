# -*- coding: utf-8 -*-
"""
Generate additional prompts specifically for C5 and C6 (HOTS) - 50 per batch
"""
import json
import sys
import io
import random

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def smart_truncate(text, max_length=600):
    """Truncate text at sentence boundary to avoid incomplete sentences."""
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

# Bloom's Taxonomy definitions for C5 and C6
HOTS_LEVELS = {
    "C5": {
        "name": "Mengevaluasi (Evaluating)",
        "description": "Membuat penilaian berdasarkan kriteria dan standar; mengkritisi, menilai, membandingkan secara kritis.",
        "kata_kerja": "Nilai, Kritik, Justifikasi, Rekomendasikan, Simpulkan, Bandingkan kelebihan/kekurangan, Berikan pendapat",
        "contoh_pola": [
            "Menurut Anda, apa kelebihan dan kekurangan dari...?",
            "Bagaimana Anda menilai keputusan/tindakan...?",
            "Apakah menurut Anda... sudah tepat? Berikan alasannya!",
            "Apa yang bisa dikritisi dari...?",
            "Rekomendasikan solusi terbaik untuk...",
        ]
    },
    "C6": {
        "name": "Mencipta (Creating)",
        "description": "Menempatkan elemen-elemen bersama untuk membentuk keseluruhan yang koheren atau fungsional; merancang, mendesain, menciptakan sesuatu yang baru.",
        "kata_kerja": "Rancang, Desain, Ciptakan, Rencanakan, Formulasikan, Susun, Kembangkan, Buat skenario",
        "contoh_pola": [
            "Rancang sebuah... berdasarkan informasi di atas!",
            "Bagaimana Anda akan mendesain/merancang...?",
            "Ciptakan/Susun sebuah... yang menggabungkan...",
            "Buat skenario alternatif jika...!",
            "Formulasikan strategi untuk...",
        ]
    }
}

def get_hots_definition(level):
    """Generate definition text for a specific HOTS level"""
    info = HOTS_LEVELS[level]
    text = f"""Level {level} ({info['name']}):
- Definisi: {info['description']}
- Kata kerja: {info['kata_kerja']}
- Contoh pola pertanyaan:
"""
    for pola in info['contoh_pola']:
        text += f"  • {pola}\n"
    return text

def generate_hots_prompts():
    # Load training data
    with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Use all available contexts
    all_contexts = data.copy()
    random.seed(123)  # Different seed from V6 to get different samples
    random.shuffle(all_contexts)
    
    batch_size = 50
    samples_per_level = 350
    batches_per_level = samples_per_level // batch_size  # 7 batches each
    
    print("="*70)
    print("GENERATING HOTS (C5 & C6) PROMPTS")
    print("="*70)
    print(f"  Batch size: {batch_size} contexts per batch")
    print(f"  C5 batches: {batches_per_level} (total {batches_per_level * batch_size} questions)")
    print(f"  C6 batches: {batches_per_level} (total {batches_per_level * batch_size} questions)")
    print("="*70)
    
    batch_counter = 1
    context_idx = 0
    
    for level in ["C5", "C6"]:
        print(f"\n[{level}] Generating {batches_per_level} batches...")
        level_def = get_hots_definition(level)
        
        for batch_num in range(batches_per_level):
            samples = all_contexts[context_idx:context_idx + batch_size]
            context_idx += batch_size
            
            if len(samples) < batch_size:
                # Wrap around if needed
                context_idx = 0
                random.shuffle(all_contexts)
                samples = all_contexts[:batch_size]
                context_idx = batch_size
            
            prompt = f"""Saya sedang membuat dataset untuk sistem Question Generation tingkat tinggi (HOTS).
Tolong buatkan pertanyaan KHUSUS level {level} untuk setiap context di bawah ini.

{level_def}

PENTING:
- Pertanyaan HARUS membutuhkan pemikiran kritis tingkat tinggi
- JANGAN buat pertanyaan yang jawabannya langsung ada di teks (itu C1/C2)
- Pertanyaan harus mendorong siswa untuk {'mengevaluasi, menilai, atau mengkritisi' if level == 'C5' else 'merancang, menciptakan, atau menyusun sesuatu baru'}
- Gunakan Bahasa Indonesia yang natural

CONTEXTS (Buatkan 1 pertanyaan {level} untuk masing-masing):

"""
            
            for i, sample in enumerate(samples, 1):
                raw_ctx = sample.get('context', sample.get('input_text', ''))
                ctx = smart_truncate(raw_ctx, max_length=500)
                prompt += f"{i}. {ctx}\n\n"
            
            prompt += f"""FORMAT OUTPUT (JSON Array):
[
  {{"context_id": 1, "question": "..."}},
  {{"context_id": 2, "question": "..."}},
  ...
]

Ingat: Semua pertanyaan HARUS level {level} ({'Mengevaluasi' if level == 'C5' else 'Mencipta'})!
Generate pertanyaan untuk semua {batch_size} context di atas.
"""
            
            filename = f'prompts/batch_v6_hots_{level.lower()}_{batch_num+1}.txt'
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(prompt)
            
            print(f"  Created: {filename}")
            batch_counter += 1
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total batches created: {batch_counter - 1}")
    print(f"Total questions to generate: {(batch_counter - 1) * batch_size}")
    print("\nFiles created:")
    print("  C5: batch_v6_hots_c5_1.txt ... batch_v6_hots_c5_7.txt")
    print("  C6: batch_v6_hots_c6_1.txt ... batch_v6_hots_c6_7.txt")
    print("\nAfter getting responses, save them to:")
    print("  prompts/response_batch_v6_hots_c5_X.json")
    print("  prompts/response_batch_v6_hots_c6_X.json")

if __name__ == "__main__":
    generate_hots_prompts()
