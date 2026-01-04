# -*- coding: utf-8 -*-
"""
Generate Claude prompts for Bloom's Taxonomy (C1-C6) questions - V6
"""
import json
import sys
import io
import random
import re

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def smart_truncate(text, max_length=600):
    """Truncate text at sentence boundary to avoid incomplete sentences."""
    if len(text) <= max_length:
        return text
    
    # Find the last sentence-ending punctuation before max_length
    truncated = text[:max_length]
    
    # Look for last complete sentence (ending with . ! ? or Indonesian patterns)
    # Find the last occurrence of sentence-ending punctuation
    last_period = truncated.rfind('.')
    last_exclaim = truncated.rfind('!')
    last_question = truncated.rfind('?')
    
    # Get the maximum position among all sentence endings
    last_sentence_end = max(last_period, last_exclaim, last_question)
    
    if last_sentence_end > max_length * 0.4:  # Only use if we keep at least 40% of text
        return text[:last_sentence_end + 1].strip()
    
    # Fallback: if no good sentence boundary, at least cut at last space
    last_space = truncated.rfind(' ')
    if last_space > max_length * 0.7:
        return text[:last_space].strip() + "..."
    
    return truncated.strip() + "..."

# Bloom's Taxonomy definitions
BLOOM_LEVELS = {
    "C1": {
        "name": "Mengingat (Remembering)",
        "description": "Mengambil kembali pengetahuan dari memori jangka panjang.",
        "kata_kerja": "Sebutkan, Apa, Dimana, Kapan, Siapa, Definisikan"
    },
    "C2": {
        "name": "Memahami (Understanding)", 
        "description": "Membangun makna dari pesan instruksional; menafsirkan, memberikan contoh, mengklasifikasikan.",
        "kata_kerja": "Jelaskan, Uraikan, Ringkas, Bandingkan (sederhana), Klasifikasikan"
    },
    "C3": {
        "name": "Menerapkan (Applying)",
        "description": "Melaksanakan atau menggunakan prosedur dalam situasi tertentu (situasi yang diberikan).",
        "kata_kerja": "Terapkan, Hitung, Gunakan, Demonstrasikan, Sesuaikan"
    },
    "C4": {
        "name": "Menganalisis (Analyzing)",
        "description": "Memecah materi menjadi bagian-bagian penyusunnya dan menentukan bagaimana bagian-bagian itu saling berhubungan.",
        "kata_kerja": "Analisis, Bandingkan (mendalam), Identifikasi penyebab, Temukan bukti, Mengapa"
    },
    "C5": {
        "name": "Mengevaluasi (Evaluating)",
        "description": "Membuat penilaian berdasarkan kriteria dan standar.",
        "kata_kerja": "Nilai, Kritik, Justifikasi, Rekomendasikan, Simpulkan"
    },
    "C6": {
        "name": "Mencipta (Creating)",
        "description": "Menempatkan elemen-elemen bersama untuk membentuk keseluruhan yang koheren atau fungsional.",
        "kata_kerja": "Rancang, Desain, Ciptakan, Rencanakan, Formulasikan"
    }
}

def get_bloom_definitions():
    """Generate Bloom's Taxonomy definition text for prompts"""
    lines = []
    for level, info in BLOOM_LEVELS.items():
        lines.append(f"- {level} ({info['name']}): {info['description']} (Kata kerja: {info['kata_kerja']})")
    return "\n".join(lines)

def generate_prompts():
    # Load training data
    with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Get all samples (we'll assign different C-levels)
    all_samples = data[:400]  # Take first 400 samples
    
    # Shuffle and assign levels cyclically
    random.seed(42)
    random.shuffle(all_samples)
    
    levels = ["C1", "C2", "C3", "C4", "C5", "C6"]
    
    # Create batch prompts
    batch_size = 20
    num_batches = 20  # 20 batches x 20 samples = 400 questions
    
    bloom_defs = get_bloom_definitions()
    
    for batch_num in range(num_batches):
        start = batch_num * batch_size
        end = start + batch_size
        samples = all_samples[start:end]
        
        if not samples:
            break
        
        prompt = f"""Saya sedang membuat dataset untuk sistem Question Generation di bidang pendidikan.
Tolong buatkan pertanyaan berdasarkan TAKSONOMI BLOOM (C1-C6) untuk setiap context di bawah ini.

Berikut adalah definisi Level Kognitif (Bloom's Taxonomy) yang saya targetkan:

{bloom_defs}

CONTEXTS DAN TARGET LEVEL:

"""
        
        for i, sample in enumerate(samples, 1):
            raw_ctx = sample.get('context', sample.get('input_text', ''))
            ctx = smart_truncate(raw_ctx, max_length=600)
            target_level = levels[(start + i - 1) % 6]
            prompt += f"{i}. [TARGET: {target_level}] Context: {ctx}\n\n"
        
        prompt += """FORMAT OUTPUT (JSON Array):
[
  {
    "context_id": 1,
    "target_level": "C...",
    "question": "..."
  },
  ...
]

Pastikan pertanyaan yang dibuat BENAR-BENAR mencerminkan level kognitif yang diminta. 
- C1/C2 harus eksplisit ada di teks.
- C4/C5/C6 harus membutuhkan pemikiran kritis dan tidak sekadar menyalin teks.
- Gunakan Bahasa Indonesia yang natural.
"""
        
        # Save to file
        with open(f'prompts/batch_v6_{batch_num+1}.txt', 'w', encoding='utf-8') as f:
            f.write(prompt)
        
        print(f'Created: prompts/batch_v6_{batch_num+1}.txt ({len(samples)} contexts)')
    
    print(f'\nDone! Created {num_batches} batch files.')
    print('Copy each batch file to Claude/Gemini.')
    print('After getting responses, save them to prompts/response_batch_v6_X.json')

if __name__ == "__main__":
    generate_prompts()
