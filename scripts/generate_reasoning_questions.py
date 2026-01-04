# -*- coding: utf-8 -*-
"""
Phase 2: Generate Synthetic Reasoning Questions
Create Medium-level questions (mengapa, bagaimana) from existing contexts
"""
import json
import sys
import io
import re
import random
from collections import defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ============================================================
# QUESTION TEMPLATES FOR REASONING
# ============================================================

# Templates for generating reasoning questions
REASONING_TEMPLATES = {
    'mengapa': [
        "Mengapa {subject} {action}?",
        "Mengapa {event} terjadi?",
        "Apa alasan {subject} {action}?",
        "Apa yang menyebabkan {event}?",
    ],
    'bagaimana': [
        "Bagaimana {process} berlangsung?",
        "Bagaimana {subject} dapat {action}?",
        "Bagaimana proses {process}?",
    ],
    'hubungan': [
        "Apa hubungan antara {subject1} dan {subject2}?",
        "Apa pengaruh {subject} terhadap {object}?",
        "Apa dampak {event} terhadap {object}?",
    ]
}

# Pattern extractors from context
def extract_entities_from_context(context):
    """Extract potential subjects, events, objects from context"""
    entities = {
        'subjects': [],
        'events': [],
        'processes': [],
        'locations': [],
        'dates': []
    }
    
    # Extract capitalized words (potential names/subjects)
    words = context.split()
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^\w]', '', word)
        if clean_word and clean_word[0].isupper() and len(clean_word) > 2:
            entities['subjects'].append(clean_word)
    
    # Extract date patterns
    date_patterns = re.findall(r'\d{1,2}\s+\w+\s+\d{4}|\d{4}|abad ke-\d+', context)
    entities['dates'] = date_patterns
    
    # Extract location indicators
    loc_patterns = re.findall(r'di\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)', context)
    entities['locations'] = loc_patterns
    
    return entities

def generate_reasoning_question(context, original_easy_question):
    """Generate a reasoning question based on context and original question"""
    
    entities = extract_entities_from_context(context)
    original_q = original_easy_question.lower()
    
    questions = []
    
    # Get main subject from original question or context
    subjects = entities['subjects'][:3] if entities['subjects'] else ['hal ini', 'peristiwa ini']
    
    # Strategy 1: Convert "kapan" to "mengapa pada waktu itu"
    if 'kapan' in original_q and entities['dates']:
        date = entities['dates'][0]
        subject = subjects[0] if subjects else 'peristiwa ini'
        questions.append(f"Mengapa {subject} terjadi pada {date}?")
        questions.append(f"Apa yang menyebabkan {subject} terjadi?")
    
    # Strategy 2: Convert "dimana" to "mengapa di lokasi itu"
    if ('dimana' in original_q or 'di mana' in original_q) and entities['locations']:
        loc = entities['locations'][0]
        subject = subjects[0] if subjects else 'hal ini'
        questions.append(f"Mengapa {subject} berada di {loc}?")
        questions.append(f"Apa pengaruh lokasi {loc} terhadap {subject}?")
    
    # Strategy 3: Convert "siapa" to "mengapa orang itu"
    if 'siapa' in original_q:
        subject = subjects[0] if subjects else 'orang tersebut'
        questions.append(f"Mengapa {subject} melakukan hal tersebut?")
        questions.append(f"Apa yang memotivasi {subject}?")
    
    # Strategy 4: Convert "apa" to "bagaimana/mengapa"
    if original_q.startswith('apa ') or 'apakah' in original_q:
        subject = subjects[0] if subjects else 'hal ini'
        questions.append(f"Bagaimana {subject} terjadi?")
        questions.append(f"Mengapa {subject} penting?")
    
    # Strategy 5: General context-based questions
    if len(subjects) >= 2:
        questions.append(f"Apa hubungan antara {subjects[0]} dan {subjects[1]}?")
    
    if entities['dates'] and subjects:
        questions.append(f"Apa dampak {subjects[0]} terhadap sejarah?")
    
    # Filter out questions that are too generic
    good_questions = []
    for q in questions:
        # Must contain actual content, not just placeholders
        if 'hal ini' not in q and 'peristiwa ini' not in q and len(q) > 20:
            good_questions.append(q)
    
    # Return best question or a default
    if good_questions:
        return random.choice(good_questions)
    elif subjects:
        return f"Mengapa {subjects[0]} penting dalam konteks ini?"
    else:
        return None

# ============================================================
# MAIN PROCESSING
# ============================================================

def generate_synthetic_questions(input_file, output_file, target_count=500):
    """Generate synthetic reasoning questions"""
    
    print(f"Loading {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Filter to get Easy questions (use their contexts for new Medium questions)
    easy_samples = [x for x in data if x.get('difficulty_level') == 'easy']
    
    print(f"Found {len(easy_samples)} Easy samples to generate reasoning questions from")
    
    # Generate new Medium questions
    synthetic_questions = []
    used_contexts = set()
    
    for sample in easy_samples:
        if len(synthetic_questions) >= target_count:
            break
            
        context = sample.get('context', sample.get('input_text', ''))
        original_question = sample.get('target_text', '')
        
        # Skip if context too short or already used
        if len(context) < 100 or context in used_contexts:
            continue
        
        # Generate reasoning question
        new_question = generate_reasoning_question(context, original_question)
        
        if new_question and len(new_question) > 15:
            # Create input text with difficulty prefix
            input_text = f"generate medium question: {context}"
            
            synthetic_questions.append({
                'input_text': input_text,
                'target_text': new_question,
                'context': context,
                'difficulty_level': 'medium',
                'difficulty_score': 6,  # Medium difficulty
                'synthetic': True,
                'source_question': original_question
            })
            
            used_contexts.add(context)
    
    print(f"Generated {len(synthetic_questions)} synthetic Medium questions")
    
    # Save synthetic questions
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(synthetic_questions, f, ensure_ascii=False, indent=2)
    
    return synthetic_questions

# ============================================================
# RUN
# ============================================================

if __name__ == '__main__':
    print("="*70)
    print("PHASE 2: GENERATE SYNTHETIC REASONING QUESTIONS")
    print("="*70)
    
    # Generate from relabeled training data
    input_file = 'data/train_relabeled.json'
    output_file = 'data/synthetic_reasoning_questions.json'
    
    synthetic = generate_synthetic_questions(input_file, output_file, target_count=600)
    
    # Show samples
    print("\n" + "="*70)
    print("SAMPLE GENERATED QUESTIONS")
    print("="*70)
    
    for i, q in enumerate(synthetic[:15]):
        print(f"\n[{i+1}] Context: {q['context'][:80]}...")
        print(f"    Original: {q['source_question']}")
        print(f"    Generated: {q['target_text']}")
    
    # Analyze question types
    print("\n" + "="*70)
    print("QUESTION TYPE DISTRIBUTION")
    print("="*70)
    
    mengapa_count = sum(1 for q in synthetic if 'mengapa' in q['target_text'].lower())
    bagaimana_count = sum(1 for q in synthetic if 'bagaimana' in q['target_text'].lower())
    hubungan_count = sum(1 for q in synthetic if 'hubungan' in q['target_text'].lower() or 'pengaruh' in q['target_text'].lower() or 'dampak' in q['target_text'].lower())
    
    print(f"\n  Mengapa (why): {mengapa_count} ({mengapa_count/len(synthetic)*100:.1f}%)")
    print(f"  Bagaimana (how): {bagaimana_count} ({bagaimana_count/len(synthetic)*100:.1f}%)")
    print(f"  Hubungan/Pengaruh: {hubungan_count} ({hubungan_count/len(synthetic)*100:.1f}%)")
    
    print("\n" + "="*70)
    print("PHASE 2 COMPLETE!")
    print("="*70)
    print(f"\nOutput: {output_file}")
    print(f"Total synthetic questions: {len(synthetic)}")
