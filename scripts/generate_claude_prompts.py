# -*- coding: utf-8 -*-
"""
Generate Claude prompts for better synthetic questions
"""
import json
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Get easy samples for generating medium questions
easy = [x for x in data if x.get('difficulty_level') == 'easy']

# Create batch prompts
batch_size = 25
num_batches = 4

for batch_num in range(num_batches):
    start = batch_num * batch_size
    end = start + batch_size
    samples = easy[start:end]
    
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
    
    # Save to file
    with open(f'prompts/batch_{batch_num+1}.txt', 'w', encoding='utf-8') as f:
        f.write(prompt)
    
    print(f'Created: prompts/batch_{batch_num+1}.txt ({len(samples)} contexts)')

print('\nDone! Copy each batch file to Claude.')
print('After getting responses, save them to prompts/response_batch_X.json')
