# -*- coding: utf-8 -*-
"""
Test V6 Model with Bloom's Taxonomy (C1-C6) levels
"""
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Bloom's Taxonomy Level Definitions
BLOOM_LEVELS = {
    "C1": "Mengingat (Remembering)",
    "C2": "Memahami (Understanding)",
    "C3": "Menerapkan (Applying)",
    "C4": "Menganalisis (Analyzing)",
    "C5": "Mengevaluasi (Evaluating)",
    "C6": "Mencipta (Creating)"
}

def load_model():
    """Load the V6 model and tokenizer"""
    model_path = "models/questify-difficulty-aware-qg-v6"
    
    print("Loading model...")
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded on {device}")
    return model, tokenizer, device

def generate_question(model, tokenizer, device, context, level):
    """Generate a question for given context and cognitive level"""
    # Format input like training data
    input_text = f"generate {level.lower()} question: {context}"
    
    inputs = tokenizer(
        input_text,
        max_length=256,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=64,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2
        )
    
    question = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return question

def test_all_levels(model, tokenizer, device, context):
    """Test question generation for all C1-C6 levels"""
    print("\n" + "="*70)
    print("CONTEXT:")
    print(context[:200] + "..." if len(context) > 200 else context)
    print("="*70)
    
    for level in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        question = generate_question(model, tokenizer, device, context, level)
        print(f"\n[{level}] {BLOOM_LEVELS[level]}")
        print(f"   → {question}")

def main():
    print("="*70)
    print("QUESTIFY V6 - BLOOM'S TAXONOMY TEST")
    print("="*70)
    
    model, tokenizer, device = load_model()
    
    # Test contexts
    test_contexts = [
        # Context 1: Sejarah
        """Proklamasi Kemerdekaan Indonesia dikumandangkan pada tanggal 17 Agustus 1945 
        oleh Soekarno dan Mohammad Hatta di Jalan Pegangsaan Timur 56, Jakarta. 
        Peristiwa ini menandai lahirnya negara Indonesia yang merdeka dari penjajahan.""",
        
        # Context 2: Sains
        """Fotosintesis adalah proses pembuatan makanan oleh tumbuhan hijau dengan 
        bantuan cahaya matahari. Dalam proses ini, karbon dioksida dan air diubah 
        menjadi glukosa dan oksigen. Klorofil berperan sebagai pigmen yang menyerap 
        cahaya untuk proses ini.""",
        
        # Context 3: Teknologi
        """Kecerdasan buatan (AI) adalah cabang ilmu komputer yang berfokus pada 
        pembuatan mesin yang dapat melakukan tugas-tugas yang biasanya memerlukan 
        kecerdasan manusia. Contoh penerapan AI termasuk pengenalan suara, 
        pengenalan gambar, dan kendaraan otonom."""
    ]
    
    for i, context in enumerate(test_contexts, 1):
        print(f"\n\n{'#'*70}")
        print(f"# TEST {i}")
        print(f"{'#'*70}")
        test_all_levels(model, tokenizer, device, context)
    
    print("\n\n" + "="*70)
    print("✓ Testing complete!")
    print("="*70)

if __name__ == "__main__":
    main()
