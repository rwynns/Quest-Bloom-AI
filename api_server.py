# -*- coding: utf-8 -*-
"""
QuestifyEdu - Question Generation API Server V8
FastAPI server for serving model V8 with Bloom's Taxonomy (C1-C6)
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/questify-difficulty-aware-qg-v8"
MODEL_VERSION = "v8"
HOST = "0.0.0.0"
PORT = 5000

# Bloom's Taxonomy Levels
BLOOM_LEVELS = {
    "c1": {"name": "Mengingat", "en": "Remembering", "description": "Fakta langsung dari teks"},
    "c2": {"name": "Memahami", "en": "Understanding", "description": "Menjelaskan dengan kata sendiri"},
    "c3": {"name": "Menerapkan", "en": "Applying", "description": "Menggunakan untuk situasi baru"},
    "c4": {"name": "Menganalisis", "en": "Analyzing", "description": "Menemukan hubungan dan penyebab"},
    "c5": {"name": "Mengevaluasi", "en": "Evaluating", "description": "Menilai dan memberikan justifikasi"},
    "c6": {"name": "Mencipta", "en": "Creating", "description": "Merancang sesuatu yang baru"}
}

# ============================================================
# INITIALIZE APP
# ============================================================

app = FastAPI(
    title="QuestifyEdu Question Generation API V8",
    description="API for generating Bloom's Taxonomy questions (C1-C6) in Bahasa Indonesia",
    version="2.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# LOAD MODEL
# ============================================================

print("="*60)
print("QuestifyEdu API Server - V8 (Bloom's Taxonomy)")
print("="*60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

print(f"Loading model from: {MODEL_PATH}...")
try:
    tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    print(f"[OK] Model loaded: {model.num_parameters():,} parameters")
    MODEL_LOADED = True
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    MODEL_LOADED = False

print("="*60)

# ============================================================
# REQUEST/RESPONSE MODELS
# ============================================================

class GenerateRequest(BaseModel):
    context: str
    level: str = "c1"  # c1, c2, c3, c4, c5, c6
    num_beams: Optional[int] = 4
    max_length: Optional[int] = 64

class GenerateResponse(BaseModel):
    question: str
    level: str
    level_name: str
    level_description: str
    model_version: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    model_version: str
    available_levels: dict

# ============================================================
# GENERATION FUNCTION
# ============================================================

def generate_question(context: str, level: str, num_beams: int = 4, max_length: int = 64) -> str:
    """Generate a question based on context and Bloom's level"""
    
    # Validate level
    level = level.lower()
    if level not in BLOOM_LEVELS:
        level = "c1"
    
    input_text = f"generate {level} question: {context}"
    
    inputs = tokenizer(
        input_text,
        max_length=512,
        truncation=True,
        return_tensors='pt'
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=2
        )
    
    question = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return question

# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint - API info"""
    return {
        "name": "QuestifyEdu Question Generation API",
        "version": "2.0.0",
        "model_version": MODEL_VERSION,
        "bloom_levels": list(BLOOM_LEVELS.keys()),
        "endpoints": {
            "generate": "POST /generate",
            "health": "GET /health",
            "levels": "GET /levels"
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="ok" if MODEL_LOADED else "error",
        model_loaded=MODEL_LOADED,
        device=str(device),
        model_version=MODEL_VERSION,
        available_levels=BLOOM_LEVELS
    )

@app.get("/levels", tags=["Info"])
async def get_levels():
    """Get available Bloom's Taxonomy levels"""
    return {
        "levels": BLOOM_LEVELS,
        "description": "Bloom's Taxonomy Cognitive Levels for Question Generation"
    }

@app.post("/generate", response_model=GenerateResponse, tags=["Generation"])
async def generate(request: GenerateRequest):
    """
    Generate a question based on context and Bloom's Taxonomy level
    
    - **context**: Input text to generate question from
    - **level**: Bloom's level (c1, c2, c3, c4, c5, c6)
    - **num_beams**: Beam search parameter (default: 4)
    - **max_length**: Maximum question length (default: 64)
    """
    
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.context or len(request.context.strip()) < 10:
        raise HTTPException(status_code=400, detail="Context too short (min 10 characters)")
    
    level = request.level.lower()
    if level not in BLOOM_LEVELS:
        raise HTTPException(status_code=400, detail=f"Invalid level. Use: {list(BLOOM_LEVELS.keys())}")
    
    try:
        question = generate_question(
            context=request.context,
            level=level,
            num_beams=request.num_beams or 4,
            max_length=request.max_length or 64
        )
        
        level_info = BLOOM_LEVELS[level]
        
        return GenerateResponse(
            question=question,
            level=level.upper(),
            level_name=f"{level_info['name']} ({level_info['en']})",
            level_description=level_info['description'],
            model_version=MODEL_VERSION
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    import uvicorn
    print(f"\nStarting server at http://{HOST}:{PORT}")
    print(f"API docs at http://localhost:{PORT}/docs")
    uvicorn.run(app, host=HOST, port=PORT)
