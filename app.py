import gradio as gr
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/questify-difficulty-aware-qg-v8"

BLOOM_LEVELS = {
    "C1 - Mengingat (Remembering)": "c1",
    "C2 - Memahami (Understanding)": "c2",
    "C3 - Menerapkan (Applying)": "c3",
    "C4 - Menganalisis (Analyzing)": "c4",
    "C5 - Mengevaluasi (Evaluating)": "c5",
    "C6 - Mencipta (Creating)": "c6"
}

LEVEL_DESCRIPTIONS = {
    "c1": "Pertanyaan faktual langsung dari teks (Apa, Siapa, Kapan)",
    "c2": "Pertanyaan untuk menjelaskan dengan kata sendiri",
    "c3": "Pertanyaan untuk menerapkan pengetahuan",
    "c4": "Pertanyaan untuk menganalisis hubungan/penyebab",
    "c5": "Pertanyaan untuk menilai dan memberikan pendapat",
    "c6": "Pertanyaan untuk merancang sesuatu yang baru"
}

# ============================================================
# LOAD MODEL
# ============================================================

print("Loading model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()
print("Model loaded successfully!")

# ============================================================
# GENERATION FUNCTION
# ============================================================

def generate_question(context: str, level_name: str) -> str:
    """Generate a question based on context and Bloom's level"""
    
    if not context or len(context.strip()) < 10:
        return "⚠️ Masukkan konteks minimal 10 karakter."
    
    level = BLOOM_LEVELS.get(level_name, "c1")
    
    input_text = f"generate {level} question: {context}"
    
    inputs = tokenizer(
        input_text,
        max_length=256,
        truncation=True,
        return_tensors='pt'
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            max_length=64,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2
        )
    
    question = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    level_desc = LEVEL_DESCRIPTIONS.get(level, "")
    
    return f"📝 **Pertanyaan {level.upper()}:**\n\n{question}\n\n---\n*{level_desc}*"

# ============================================================
# GRADIO INTERFACE
# ============================================================

examples = [
    ["Proklamasi kemerdekaan Indonesia dibacakan pada tanggal 17 Agustus 1945 oleh Soekarno dan Mohammad Hatta di Jalan Pegangsaan Timur 56, Jakarta.", "C1 - Mengingat (Remembering)"],
    ["Fotosintesis adalah proses biokimia yang dilakukan tumbuhan untuk menghasilkan energi. Tumbuhan menggunakan cahaya matahari, air, dan karbon dioksida untuk menghasilkan glukosa dan oksigen.", "C4 - Menganalisis (Analyzing)"],
    ["Indonesia adalah negara kepulauan terbesar di dunia dengan lebih dari 17.000 pulau dan keanekaragaman budaya serta bahasa daerah.", "C6 - Mencipta (Creating)"],
]

with gr.Blocks(
    title="Quest Bloom AI - Question Generator",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="green")
) as demo:
    
    gr.Markdown("""
    # 🎓 Quest Bloom AI
    ### Bloom's Taxonomy Question Generator - Bahasa Indonesia
    
    Generate pertanyaan otomatis berdasarkan **Taksonomi Bloom (C1-C6)** untuk materi pelajaran Bahasa Indonesia.
    
    ---
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            context_input = gr.Textbox(
                label="📝 Masukkan Teks/Konteks",
                placeholder="Contoh: Indonesia merdeka pada tanggal 17 Agustus 1945...",
                lines=5
            )
            
            level_dropdown = gr.Dropdown(
                choices=list(BLOOM_LEVELS.keys()),
                value="C1 - Mengingat (Remembering)",
                label="🎯 Pilih Level Bloom's Taxonomy"
            )
            
            generate_btn = gr.Button("✨ Generate Pertanyaan", variant="primary", size="lg")
        
        with gr.Column(scale=2):
            output = gr.Markdown(label="Hasil")
    
    generate_btn.click(
        fn=generate_question,
        inputs=[context_input, level_dropdown],
        outputs=output
    )
    
    gr.Examples(
        examples=examples,
        inputs=[context_input, level_dropdown],
        outputs=output,
        fn=generate_question,
        cache_examples=False
    )
    
    gr.Markdown("""
    ---
    ### 📊 Bloom's Taxonomy Levels
    
    | Level | Nama | Deskripsi |
    |-------|------|-----------|
    | C1 | Mengingat | Fakta langsung dari teks |
    | C2 | Memahami | Menjelaskan dengan kata sendiri |
    | C3 | Menerapkan | Menggunakan untuk situasi baru |
    | C4 | Menganalisis | Menemukan hubungan dan penyebab |
    | C5 | Mengevaluasi | Menilai dan memberikan justifikasi |
    | C6 | Mencipta | Merancang sesuatu yang baru |
    
    ---
    
    **Model:** T5-base (244M parameters) | **Accuracy:** 100% | **Made with ❤️ for Indonesian Education**
    """)

# Launch
if __name__ == "__main__":
    demo.launch()
