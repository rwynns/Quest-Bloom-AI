# -*- coding: utf-8 -*-
"""
Phase 1: Fix Dataset Labels
Re-label mislabeled questions based on cognitive level
"""
import json
import sys
import io
import re
import shutil
from datetime import datetime

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ============================================================
# CLASSIFICATION FUNCTIONS
# ============================================================

def is_factual_question(question):
    """Check if question is factual (Level 1: Remember)"""
    q = question.lower().strip()
    
    # Strong factual indicators (first word)
    factual_starters = ['kapan', 'dimana', 'di mana', 'siapa', 'siapakah', 
                        'berapa', 'tanggal', 'tahun']
    
    first_word = re.sub(r'[^\w]', '', q.split()[0]) if q.split() else ''
    
    for starter in factual_starters:
        if q.startswith(starter) or first_word == starter.replace(' ', ''):
            return True
    
    return False

def is_reasoning_question(question):
    """Check if question requires reasoning (Level 3-4: Apply/Analyze)"""
    q = question.lower().strip()
    
    # Strong reasoning indicators
    reasoning_patterns = [
        'mengapa', 'kenapa', 'bagaimana',
        'apa hubungan', 'apa pengaruh', 'apa dampak', 'apa akibat',
        'apa perbedaan', 'apa persamaan', 'bandingkan',
        'jelaskan mengapa', 'jelaskan bagaimana',
        'apa yang menyebabkan', 'apa alasan'
    ]
    
    for pattern in reasoning_patterns:
        if pattern in q:
            return True
    
    return False

def classify_question(question):
    """Classify question as 'easy', 'medium', or 'keep' (no change needed)"""
    if is_reasoning_question(question):
        return 'medium'
    elif is_factual_question(question):
        return 'easy'
    else:
        return 'keep'  # Keep original label

# ============================================================
# MAIN PROCESSING
# ============================================================

def process_dataset(input_file, output_file):
    """Process dataset and fix labels"""
    
    print(f"Loading {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} samples")
    
    # Stats
    stats = {
        'total': len(data),
        'easy_to_medium': 0,
        'medium_to_easy': 0,
        'unchanged': 0
    }
    
    # Process each sample
    fixed_data = []
    changes = []
    
    for item in data:
        original_label = item.get('difficulty_level', 'unknown')
        question = item.get('target_text', '')
        
        # Classify based on question content
        suggested_label = classify_question(question)
        
        if suggested_label == 'keep':
            # No strong signal, keep original
            new_label = original_label
            stats['unchanged'] += 1
        elif suggested_label != original_label:
            # Label should change
            new_label = suggested_label
            if original_label == 'easy' and new_label == 'medium':
                stats['easy_to_medium'] += 1
                changes.append({
                    'question': question,
                    'from': 'easy',
                    'to': 'medium'
                })
            elif original_label == 'medium' and new_label == 'easy':
                stats['medium_to_easy'] += 1
                changes.append({
                    'question': question,
                    'from': 'medium',
                    'to': 'easy'
                })
        else:
            new_label = original_label
            stats['unchanged'] += 1
        
        # Create fixed item
        fixed_item = item.copy()
        fixed_item['difficulty_level'] = new_label
        fixed_item['original_label'] = original_label  # Keep track
        fixed_data.append(fixed_item)
    
    # Save fixed data
    print(f"\nSaving to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(fixed_data, f, ensure_ascii=False, indent=2)
    
    return stats, changes, fixed_data

# ============================================================
# RUN
# ============================================================

if __name__ == '__main__':
    print("="*70)
    print("PHASE 1: FIX DATASET LABELS")
    print("="*70)
    
    # Backup original
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Process training data
    print("\n[1/2] Processing TRAINING data...")
    train_input = 'data/train_qg_difficulty_conditioned_merged.json'
    train_backup = f'data/backup/train_original_{timestamp}.json'
    train_output = 'data/train_relabeled.json'
    
    # Create backup
    import os
    os.makedirs('data/backup', exist_ok=True)
    shutil.copy(train_input, train_backup)
    print(f"  Backup saved: {train_backup}")
    
    train_stats, train_changes, train_data = process_dataset(train_input, train_output)
    
    print(f"\n  Results:")
    print(f"    Total samples: {train_stats['total']}")
    print(f"    Easy -> Medium: {train_stats['easy_to_medium']}")
    print(f"    Medium -> Easy: {train_stats['medium_to_easy']}")
    print(f"    Unchanged: {train_stats['unchanged']}")
    
    # Process validation data
    print("\n[2/2] Processing VALIDATION data...")
    val_input = 'data/val_qg_difficulty_conditioned.json'
    val_backup = f'data/backup/val_original_{timestamp}.json'
    val_output = 'data/val_relabeled.json'
    
    shutil.copy(val_input, val_backup)
    print(f"  Backup saved: {val_backup}")
    
    val_stats, val_changes, val_data = process_dataset(val_input, val_output)
    
    print(f"\n  Results:")
    print(f"    Total samples: {val_stats['total']}")
    print(f"    Easy -> Medium: {val_stats['easy_to_medium']}")
    print(f"    Medium -> Easy: {val_stats['medium_to_easy']}")
    print(f"    Unchanged: {val_stats['unchanged']}")
    
    # Show sample changes
    print("\n" + "="*70)
    print("SAMPLE CHANGES (Medium -> Easy)")
    print("="*70)
    
    medium_to_easy = [c for c in train_changes if c['from'] == 'medium']
    for c in medium_to_easy[:10]:
        print(f"  - {c['question']}")
    
    print("\n" + "="*70)
    print("SAMPLE CHANGES (Easy -> Medium)")
    print("="*70)
    
    easy_to_medium = [c for c in train_changes if c['from'] == 'easy']
    for c in easy_to_medium[:10]:
        print(f"  - {c['question']}")
    
    # Final distribution
    print("\n" + "="*70)
    print("NEW DISTRIBUTION")
    print("="*70)
    
    new_easy = sum(1 for x in train_data if x['difficulty_level'] == 'easy')
    new_medium = sum(1 for x in train_data if x['difficulty_level'] == 'medium')
    
    print(f"\nTraining set:")
    print(f"  Easy: {new_easy} ({new_easy/len(train_data)*100:.1f}%)")
    print(f"  Medium: {new_medium} ({new_medium/len(train_data)*100:.1f}%)")
    
    print("\n" + "="*70)
    print("PHASE 1 COMPLETE!")
    print("="*70)
    print(f"\nOutput files:")
    print(f"  - {train_output}")
    print(f"  - {val_output}")
