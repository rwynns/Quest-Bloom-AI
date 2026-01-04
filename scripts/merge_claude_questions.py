# -*- coding: utf-8 -*-
"""
Merge Claude-generated questions with training dataset
"""
import json
import sys
import io
import random

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("="*70)
print("MERGING CLAUDE-GENERATED QUESTIONS")
print("="*70)

# Load original contexts (to match with questions)
print("\n[1/4] Loading original training data...")
with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
    train_data = json.load(f)

easy_samples = [x for x in train_data if x.get('difficulty_level') == 'easy']
print(f"  Loaded {len(easy_samples)} easy samples")

# Load all Claude responses
print("\n[2/4] Loading Claude responses...")
claude_questions = []

for batch_num in range(1, 5):
    try:
        with open(f'prompts/response_batch_{batch_num}.json', 'r', encoding='utf-8') as f:
            batch_data = json.load(f)
        
        # Match with contexts
        batch_start = (batch_num - 1) * 25
        
        for item in batch_data:
            context_id = item['context_id']
            question = item['question']
            
            # Get original context
            idx = batch_start + context_id - 1
            if idx < len(easy_samples):
                original = easy_samples[idx]
                context = original.get('context', original.get('input_text', ''))
                
                claude_questions.append({
                    'input_text': f"generate medium question: {context}",
                    'target_text': question,
                    'context': context,
                    'difficulty_level': 'medium',
                    'difficulty_score': 6,
                    'source': 'claude_generated',
                    'batch': batch_num
                })
        
        print(f"  Batch {batch_num}: {len(batch_data)} questions loaded")
    except Exception as e:
        print(f"  Batch {batch_num}: Error - {e}")

print(f"\n  Total Claude questions: {len(claude_questions)}")

# Sample quality check
print("\n[3/4] Quality check - sample questions:")
print("-"*70)
for i, q in enumerate(random.sample(claude_questions, min(5, len(claude_questions)))):
    print(f"\n  [{i+1}] {q['target_text']}")

# Create enhanced dataset v4
print("\n[4/4] Creating enhanced dataset v4...")

# Load existing enhanced data (without old synthetic)
with open('data/train_relabeled.json', 'r', encoding='utf-8') as f:
    base_data = json.load(f)

# Merge: base + claude questions
enhanced_v4 = base_data + claude_questions
random.seed(42)
random.shuffle(enhanced_v4)

# Save
with open('data/train_qg_v4_claude.json', 'w', encoding='utf-8') as f:
    json.dump(enhanced_v4, f, ensure_ascii=False, indent=2)

with open('data/val_relabeled.json', 'r', encoding='utf-8') as f:
    val_data = json.load(f)
with open('data/val_qg_v4_claude.json', 'w', encoding='utf-8') as f:
    json.dump(val_data, f, ensure_ascii=False, indent=2)

# Stats
print("\n" + "="*70)
print("DATASET V4 STATISTICS")
print("="*70)

easy = sum(1 for x in enhanced_v4 if x.get('difficulty_level') == 'easy')
medium = sum(1 for x in enhanced_v4 if x.get('difficulty_level') == 'medium')
claude = sum(1 for x in enhanced_v4 if x.get('source') == 'claude_generated')

print(f"\nTotal samples: {len(enhanced_v4)}")
print(f"  Easy: {easy} ({easy/len(enhanced_v4)*100:.1f}%)")
print(f"  Medium: {medium} ({medium/len(enhanced_v4)*100:.1f}%)")
print(f"  Claude-generated: {claude}")

print("\n" + "="*70)
print("FILES CREATED")
print("="*70)
print("  - data/train_qg_v4_claude.json")
print("  - data/val_qg_v4_claude.json")
print("\n[OK] Ready for re-training on Kaggle!")
