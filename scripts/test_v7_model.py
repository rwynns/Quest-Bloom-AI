# -*- coding: utf-8 -*-
"""
Comprehensive Test for V7 Model - Bloom's Taxonomy (C1-C6)
"""
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
import sys
import io
import re

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Bloom's Taxonomy definitions and expected patterns
BLOOM_LEVELS = {
    "C1": {
        "name": "Mengingat (Remembering)",
        "expected_keywords": ["sebutkan", "apa ", "siapa", "kapan", "di mana", "berapa", "tuliskan"],
        "forbidden_keywords": ["mengapa", "bagaimana", "analisis", "evaluasi", "rancang"]
    },
    "C2": {
        "name": "Memahami (Understanding)",
        "expected_keywords": ["jelaskan", "uraikan", "ringkas", "deskripsikan", "parafrasakan", "contoh"],
        "forbidden_keywords": ["rancang", "ciptakan", "nilai", "kritik"]
    },
    "C3": {
        "name": "Menerapkan (Applying)",
        "expected_keywords": ["terapkan", "gunakan", "hitung", "demonstrasikan", "selesaikan", "jika"],
        "forbidden_keywords": ["rancang", "ciptakan", "nilai"]
    },
    "C4": {
        "name": "Menganalisis (Analyzing)",
        "expected_keywords": ["analisis", "bandingkan", "bedakan", "penyebab", "hubungan", "mengapa", "faktor"],
        "forbidden_keywords": ["rancang", "ciptakan", "sebutkan"]
    },
    "C5": {
        "name": "Mengevaluasi (Evaluating)",
        "expected_keywords": ["nilai", "kritik", "evaluasi", "justifikasi", "rekomendasikan", "menurut anda", "apakah"],
        "forbidden_keywords": ["sebutkan", "apa nama"]
    },
    "C6": {
        "name": "Mencipta (Creating)",
        "expected_keywords": ["rancang", "desain", "ciptakan", "buat", "rencanakan", "formulasikan", "susun"],
        "forbidden_keywords": ["sebutkan", "apa nama", "kapan"]
    }
}

def load_model(model_path):
    """Load model and tokenizer"""
    print(f"Loading model from {model_path}...")
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded on {device}")
    return model, tokenizer, device

def generate_question(model, tokenizer, device, context, level):
    """Generate a question for given context and cognitive level"""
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

def analyze_question(question, level):
    """Analyze if question matches expected level patterns"""
    q_lower = question.lower()
    info = BLOOM_LEVELS[level]
    
    # Check for expected keywords
    has_expected = any(kw in q_lower for kw in info["expected_keywords"])
    
    # Check for forbidden keywords
    has_forbidden = any(kw in q_lower for kw in info["forbidden_keywords"])
    
    # Determine quality
    if has_expected and not has_forbidden:
        quality = "✅ GOOD"
        score = 2
    elif has_expected:
        quality = "⚠️ MIXED"
        score = 1
    elif not has_forbidden:
        quality = "⚠️ NEUTRAL"
        score = 1
    else:
        quality = "❌ WRONG"
        score = 0
    
    return quality, score, has_expected, has_forbidden

def run_comprehensive_test():
    print("="*80)
    print("COMPREHENSIVE V7 MODEL TEST - BLOOM'S TAXONOMY")
    print("="*80)
    
    model, tokenizer, device = load_model("models/questify-difficulty-aware-qg-v8")
    
    # Test contexts - diverse topics
    test_contexts = [
        {
            "topic": "Sejarah",
            "context": "Proklamasi Kemerdekaan Indonesia dikumandangkan pada tanggal 17 Agustus 1945 oleh Soekarno dan Mohammad Hatta di Jalan Pegangsaan Timur 56, Jakarta. Peristiwa ini menandai lahirnya negara Indonesia yang merdeka dari penjajahan Belanda dan Jepang."
        },
        {
            "topic": "Sains",
            "context": "Fotosintesis adalah proses pembuatan makanan oleh tumbuhan hijau dengan bantuan cahaya matahari. Dalam proses ini, karbon dioksida dan air diubah menjadi glukosa dan oksigen. Klorofil berperan sebagai pigmen yang menyerap cahaya."
        },
        {
            "topic": "Teknologi",
            "context": "Kecerdasan buatan (AI) adalah cabang ilmu komputer yang berfokus pada pembuatan mesin yang dapat melakukan tugas-tugas yang biasanya memerlukan kecerdasan manusia. Contoh penerapan AI termasuk pengenalan suara, pengenalan gambar, dan kendaraan otonom."
        },
        {
            "topic": "Geografi",
            "context": "Indonesia adalah negara kepulauan terbesar di dunia dengan lebih dari 17.000 pulau. Pulau-pulau utamanya meliputi Sumatera, Jawa, Kalimantan, Sulawesi, dan Papua. Luas wilayah Indonesia mencapai 1,9 juta kilometer persegi."
        },
        {
            "topic": "Budaya",
            "context": "Wayang kulit adalah seni pertunjukan tradisional Indonesia yang menggunakan boneka dari kulit kerbau. Pertunjukan ini biasanya diiringi gamelan dan dalang yang menceritakan kisah dari Ramayana atau Mahabharata."
        }
    ]
    
    results = {level: {"total": 0, "good": 0, "mixed": 0, "wrong": 0, "questions": []} 
               for level in BLOOM_LEVELS.keys()}
    
    print("\n" + "="*80)
    print("DETAILED TEST RESULTS")
    print("="*80)
    
    for ctx_info in test_contexts:
        print(f"\n{'─'*80}")
        print(f"📝 TOPIC: {ctx_info['topic']}")
        print(f"{'─'*80}")
        print(f"Context: {ctx_info['context'][:100]}...")
        
        for level in BLOOM_LEVELS.keys():
            question = generate_question(model, tokenizer, device, ctx_info['context'], level)
            quality, score, has_expected, has_forbidden = analyze_question(question, level)
            
            results[level]["total"] += 1
            results[level]["questions"].append(question)
            
            if score == 2:
                results[level]["good"] += 1
            elif score == 1:
                results[level]["mixed"] += 1
            else:
                results[level]["wrong"] += 1
            
            print(f"\n[{level}] {BLOOM_LEVELS[level]['name']}")
            print(f"   Q: {question}")
            print(f"   → {quality}")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    total_good = 0
    total_all = 0
    
    print("\n{:<5} {:<30} {:>8} {:>8} {:>8} {:>10}".format(
        "Level", "Name", "Good", "Mixed", "Wrong", "Accuracy"))
    print("-"*75)
    
    for level, data in results.items():
        good_pct = data["good"] / data["total"] * 100 if data["total"] > 0 else 0
        total_good += data["good"]
        total_all += data["total"]
        
        print("{:<5} {:<30} {:>8} {:>8} {:>8} {:>9.1f}%".format(
            level, 
            BLOOM_LEVELS[level]["name"][:28],
            data["good"],
            data["mixed"],
            data["wrong"],
            good_pct
        ))
    
    print("-"*75)
    overall_accuracy = total_good / total_all * 100 if total_all > 0 else 0
    print(f"{'OVERALL':<36} {total_good:>8} {'':<8} {'':<8} {overall_accuracy:>9.1f}%")
    
    # Quality Assessment
    print("\n" + "="*80)
    print("QUALITY ASSESSMENT")
    print("="*80)
    
    if overall_accuracy >= 70:
        print("\n🟢 EXCELLENT - Model mampu membedakan level kognitif dengan baik!")
    elif overall_accuracy >= 50:
        print("\n🟡 GOOD - Model cukup baik, tapi ada ruang untuk improvement.")
    elif overall_accuracy >= 30:
        print("\n🟠 FAIR - Model perlu lebih banyak training data.")
    else:
        print("\n🔴 POOR - Model kesulitan membedakan level kognitif.")
    
    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80)

if __name__ == "__main__":
    run_comprehensive_test()
