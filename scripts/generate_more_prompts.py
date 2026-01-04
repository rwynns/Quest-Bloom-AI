# -*- coding: utf-8 -*-
"""
Generate additional Claude prompts for 400 total questions
Currently have: 100 (batch 1-4)
Need: 300 more (batch 5-16)
"""
import json
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

easy_samples = [x for x in data if x.get('difficulty_level') == 'easy']
print(f"Total easy samples available: {len(easy_samples)}")

# Generate batches 5-16 (12 more batches = 300 questions)
batch_size = 25
start_batch = 5
end_batch = 16

for batch_num in range(start_batch, end_batch + 1):
    start = (batch_num - 1) * batch_size
    end = start + batch_size
    samples = easy_samples[start:end]
    
    if len(samples) == 0:
        print(f"  Batch {batch_num}: No more samples available")
        break
    
    prompt = """Saya sedang membuat dataset untuk melatih model Question Generation dalam Bahasa Indonesia.

Tolong buatkan 1 pertanyaan level MEDIUM untuk setiap context di bawah ini.

Kriteria pertanyaan MEDIUM:
- Membutuhkan PENALARAN (reasoning), bukan hafalan fakta
- Gunakan kata tanya: "Mengapa", "Bagaimana", "Apa pengaruh", "Apa yang menyebabkan"
- Natural dalam Bahasa Indonesia
- Relevan dengan isi context

CONTEXTS:
"""
    
    for i, sample in enumerate(samples, 1):
        ctx = sample.get('context', sample.get('input_text', ''))[:300]
        prompt += f"\n{i}. {ctx}\n"
    
    prompt += """

FORMAT OUTPUT (JSON array):
[
  {"context_id": 1, "question": "Mengapa..."},
  {"context_id": 2, "question": "Bagaimana..."},
  ...
]

Tolong generate pertanyaan untuk semua 25 context di atas.
"""
    
    with open(f'prompts/batch_{batch_num}.txt', 'w', encoding='utf-8') as f:
        f.write(prompt)
    
    print(f"Created: prompts/batch_{batch_num}.txt ({len(samples)} contexts)")

print(f"\nDone! Created batches {start_batch}-{end_batch}")
print(f"Total new batches: {end_batch - start_batch + 1}")
print(f"Total new questions: {(end_batch - start_batch + 1) * 25}")
print(f"\nWith existing 100, total will be: 400 questions")
