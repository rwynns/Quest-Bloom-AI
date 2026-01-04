# -*- coding: utf-8 -*-
"""
Generate Enhanced Dataset with 1200 synthetic questions + 20 epochs config
"""
import json
import sys
import io
import re
import random
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ============================================================
# QUESTION GENERATION FUNCTIONS
# ============================================================

def extract_entities(context):
    entities = {'subjects': [], 'dates': [], 'locations': []}
    words = context.split()
    for word in words:
        clean = re.sub(r'[^\w]', '', word)
        if clean and clean[0].isupper() and len(clean) > 2:
            entities['subjects'].append(clean)
    entities['dates'] = re.findall(r'\d{1,2}\s+\w+\s+\d{4}|\d{4}|abad ke-\d+', context)
    entities['locations'] = re.findall(r'di\s+([A-Z][a-zA-Z]+)', context)
    return entities

def generate_reasoning_question(context, original_q):
    entities = extract_entities(context)
    subjects = entities['subjects'][:3] if entities['subjects'] else ['hal ini']
    original_lower = original_q.lower()
    questions = []
    
    # Multiple strategies
    if 'kapan' in original_lower and entities['dates']:
        questions.append(f"Mengapa {subjects[0]} terjadi pada waktu tersebut?")
        questions.append(f"Apa yang menyebabkan {subjects[0]} terjadi?")
        questions.append(f"Bagaimana {subjects[0]} mempengaruhi sejarah?")
    
    if ('dimana' in original_lower or 'di mana' in original_lower) and entities['locations']:
        loc = entities['locations'][0]
        questions.append(f"Mengapa {subjects[0]} berada di {loc}?")
        questions.append(f"Apa pengaruh lokasi terhadap {subjects[0]}?")
    
    if 'siapa' in original_lower and subjects:
        questions.append(f"Mengapa {subjects[0]} melakukan hal tersebut?")
        questions.append(f"Apa motivasi {subjects[0]}?")
        questions.append(f"Bagaimana {subjects[0]} mencapai tujuannya?")
    
    if original_lower.startswith('apa ') or 'apakah' in original_lower:
        questions.append(f"Bagaimana proses {subjects[0]} berlangsung?")
        questions.append(f"Mengapa {subjects[0]} penting?")
        questions.append(f"Apa dampak {subjects[0]}?")
    
    if len(subjects) >= 2:
        questions.append(f"Apa hubungan antara {subjects[0]} dan {subjects[1]}?")
        questions.append(f"Bagaimana {subjects[0]} mempengaruhi {subjects[1]}?")
    
    # Filter good questions
    good = [q for q in questions if 'hal ini' not in q and len(q) > 20]
    
    if good:
        return random.choice(good)
    elif subjects and subjects[0] != 'hal ini':
        templates = [
            f"Mengapa {subjects[0]} penting dalam konteks ini?",
            f"Apa dampak {subjects[0]} terhadap perkembangan selanjutnya?",
            f"Bagaimana {subjects[0]} mempengaruhi situasi?"
        ]
        return random.choice(templates)
    return None

# ============================================================
# MAIN
# ============================================================

print("="*70)
print("GENERATING ENHANCED DATASET (1200 synthetic + 20 epochs)")
print("="*70)

# Load relabeled data
print("\n[1/4] Loading relabeled training data...")
with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
    train_data = json.load(f)
print(f"  Loaded {len(train_data)} samples")

# Generate MORE synthetic questions (1200)
print("\n[2/4] Generating 1200 synthetic reasoning questions...")
easy_samples = [x for x in train_data if x.get('difficulty_level') == 'easy']

synthetic = []
used_contexts = set()
random.seed(42)
random.shuffle(easy_samples)

for sample in easy_samples:
    if len(synthetic) >= 1200:
        break
    
    context = sample.get('context', sample.get('input_text', ''))
    original_q = sample.get('target_text', '')
    
    if len(context) < 80 or context in used_contexts:
        continue
    
    # Generate multiple questions per context for variety
    for _ in range(2):  # Try to generate 2 questions per context
        if len(synthetic) >= 1200:
            break
        
        new_q = generate_reasoning_question(context, original_q)
        if new_q and len(new_q) > 15:
            synthetic.append({
                'input_text': f"generate medium question: {context}",
                'target_text': new_q,
                'context': context,
                'difficulty_level': 'medium',
                'difficulty_score': 6,
                'synthetic': True
            })
    
    used_contexts.add(context)

print(f"  Generated {len(synthetic)} synthetic questions")

# Save synthetic
with open('data/synthetic_enhanced.json', 'w', encoding='utf-8') as f:
    json.dump(synthetic, f, ensure_ascii=False, indent=2)

# Merge with original
print("\n[3/4] Creating enhanced dataset...")
enhanced_train = train_data + synthetic
random.shuffle(enhanced_train)

with open('data/train_qg_enhanced.json', 'w', encoding='utf-8') as f:
    json.dump(enhanced_train, f, ensure_ascii=False, indent=2)
print(f"  Total samples: {len(enhanced_train)}")

# Copy validation
with open('data/val_relabeled.json', 'r', encoding='utf-8') as f:
    val_data = json.load(f)
with open('data/val_qg_enhanced.json', 'w', encoding='utf-8') as f:
    json.dump(val_data, f, ensure_ascii=False, indent=2)

# Update config
print("\n[4/4] Updating training config...")
with open('data/training_config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

config['primary_experiment']['name'] = 'difficulty_conditioned_enhanced'
config['primary_experiment']['train_file'] = 'data/train_qg_enhanced.json'
config['primary_experiment']['val_file'] = 'data/val_qg_enhanced.json'
config['primary_experiment']['description'] = 'ENHANCED: 1200 synthetic + 20 epochs'
config['hyperparameters']['num_epochs'] = 20

with open('data/training_config.json', 'w', encoding='utf-8') as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

# Analysis
print("\n" + "="*70)
print("ENHANCED DATASET ANALYSIS")
print("="*70)

easy = sum(1 for x in enhanced_train if x.get('difficulty_level') == 'easy')
medium = sum(1 for x in enhanced_train if x.get('difficulty_level') == 'medium')

print(f"\nDistribution:")
print(f"  Easy: {easy} ({easy/len(enhanced_train)*100:.1f}%)")
print(f"  Medium: {medium} ({medium/len(enhanced_train)*100:.1f}%)")

# Cognitive level
def classify_cognitive(q):
    q = q.lower()
    if any(p in q for p in ['mengapa', 'kenapa', 'menyebabkan']):
        return 'L4: Analyze (mengapa)'
    elif 'bagaimana' in q:
        return 'L3: Apply (bagaimana)'
    elif any(p in q for p in ['hubungan', 'pengaruh', 'dampak']):
        return 'L4: Analyze (hubungan)'
    elif any(p in q for p in ['kapan', 'dimana', 'siapa', 'berapa']):
        return 'L1: Remember'
    return 'L2: Understand'

medium_samples = [x for x in enhanced_train if x.get('difficulty_level') == 'medium']
medium_levels = Counter([classify_cognitive(x['target_text']) for x in medium_samples])

print(f"\nMedium Cognitive Levels:")
for level, count in sorted(medium_levels.items()):
    print(f"  {level}: {count} ({count/len(medium_samples)*100:.1f}%)")

l34 = sum(c for l, c in medium_levels.items() if 'L3' in l or 'L4' in l)
print(f"\n  Medium L3-L4 (reasoning): {l34/len(medium_samples)*100:.1f}%")

print("\n" + "="*70)
print("FILES CREATED")
print("="*70)
print("  - data/train_qg_enhanced.json")
print("  - data/val_qg_enhanced.json")
print("  - data/training_config.json (updated to 20 epochs)")
print("\n[OK] Ready for re-training on Kaggle!")
