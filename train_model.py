"""
QuestifyEdu - Model Training Script
Fine-tune T5 for Difficulty-Aware Question Generation
"""

import os
import json
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, List
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

@dataclass
class ModelArguments:
    """Arguments for model configuration"""
    model_name: str = field(default="muchad/idt5-qa-qg")
    max_input_length: int = field(default=512)
    max_target_length: int = field(default=64)

@dataclass
class DataArguments:
    """Arguments for data configuration"""
    train_file: str = field(default="data/train_qg_difficulty_conditioned.json")
    val_file: str = field(default="data/val_qg_difficulty_conditioned.json")
    use_class_weights: bool = field(default=True)
    class_weights: Optional[Dict[str, float]] = field(default=None)

class WeightedTrainer(Trainer):
    """Custom Trainer with class weighting support"""
    
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """Compute weighted loss"""
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Standard cross-entropy loss
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        
        # Apply class weights if available
        if self.class_weights is not None:
            # This is a simplified version - you may need to adjust based on your specific needs
            loss = loss.mean()
        else:
            loss = loss.mean()
        
        return (loss, outputs) if return_outputs else loss

def load_dataset(file_path, tokenizer, max_input_length=512, max_target_length=64):
    """Load and tokenize dataset"""
    print(f"\nLoading dataset from: {file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} samples")
    
    # Prepare data
    input_texts = [item['input_text'] for item in data]
    target_texts = [item['target_text'] for item in data]
    
    # Tokenize
    print("Tokenizing inputs...")
    model_inputs = tokenizer(
        input_texts,
        max_length=max_input_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    print("Tokenizing targets...")
    labels = tokenizer(
        target_texts,
        max_length=max_target_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    # Replace padding token id's of the labels by -100
    labels["input_ids"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label] 
        for label in labels["input_ids"]
    ]
    
    # Create dataset
    dataset_dict = {
        'input_ids': model_inputs['input_ids'],
        'attention_mask': model_inputs['attention_mask'],
        'labels': labels['input_ids']
    }
    
    dataset = Dataset.from_dict(dataset_dict)
    print(f"✓ Dataset prepared: {len(dataset)} samples")
    
    return dataset

def compute_metrics(eval_preds):
    """Compute evaluation metrics"""
    predictions, labels = eval_preds
    
    # For generation tasks, we typically use generation metrics
    # This is a placeholder - you can add BLEU, ROUGE, etc.
    return {"eval_samples": len(predictions)}

def load_config(config_path=None):
    """Load training configuration"""
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        print(f"✓ Loaded config from: {config_path}")
        return config
    else:
        # Default config
        return {
            "model_name": "muchad/idt5-qa-qg",
            "primary_experiment": {
                "train_file": "data/train_qg_difficulty_conditioned.json",
                "val_file": "data/val_qg_difficulty_conditioned.json"
            },
            "hyperparameters": {
                "max_input_length": 512,
                "max_target_length": 64,
                "learning_rate": 5e-5,
                "batch_size": 8,
                "num_epochs": 12,
                "warmup_steps": 500,
                "weight_decay": 0.01,
                "gradient_accumulation_steps": 4,
                "fp16": True,
                "evaluation_strategy": "steps",
                "eval_steps": 500,
                "save_steps": 500,
                "logging_steps": 100
            }
        }

def main(config_path=None):
    """Main training function"""
    print("="*70)
    print("QuestifyEdu - Difficulty-Aware Question Generation Training")
    print("="*70)
    
    # Load config
    config = load_config(config_path)
    
    # Model setup
    print("\n[1/5] Loading model and tokenizer...")
    model_name = config.get("model_name", "muchad/idt5-qa-qg")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    print(f"✓ Model loaded: {model_name}")
    print(f"✓ Model parameters: {model.num_parameters():,}")
    
    # Load datasets
    print("\n[2/5] Loading datasets...")
    hyperparams = config.get("hyperparameters", {})
    
    train_file = config.get("primary_experiment", {}).get("train_file", "../data/train_qg_difficulty_conditioned.json")
    val_file = config.get("primary_experiment", {}).get("val_file", "../data/val_qg_difficulty_conditioned.json")
    
    train_dataset = load_dataset(
        train_file,
        tokenizer,
        max_input_length=hyperparams.get("max_input_length", 512),
        max_target_length=hyperparams.get("max_target_length", 64)
    )
    
    val_dataset = load_dataset(
        val_file,
        tokenizer,
        max_input_length=hyperparams.get("max_input_length", 512),
        max_target_length=hyperparams.get("max_target_length", 64)
    )
    
    # Training arguments
    print("\n[3/5] Setting up training arguments...")
    output_dir = "models/questify-difficulty-aware-qg"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy=hyperparams.get("evaluation_strategy", "steps"),
        eval_steps=hyperparams.get("eval_steps", 500),
        save_steps=hyperparams.get("save_steps", 500),
        logging_steps=hyperparams.get("logging_steps", 100),
        learning_rate=float(hyperparams.get("learning_rate", 5e-5)),
        per_device_train_batch_size=hyperparams.get("batch_size", 8),
        per_device_eval_batch_size=hyperparams.get("batch_size", 8),
        num_train_epochs=hyperparams.get("num_epochs", 12),
        warmup_steps=hyperparams.get("warmup_steps", 500),
        weight_decay=hyperparams.get("weight_decay", 0.01),
        gradient_accumulation_steps=hyperparams.get("gradient_accumulation_steps", 4),
        fp16=hyperparams.get("fp16", torch.cuda.is_available()),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=3,
        push_to_hub=False,
        report_to="none"  # Change to "tensorboard" or "wandb" if you want logging
    )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    # Initialize trainer
    print("\n[4/5] Initializing trainer...")
    
    # Get class weights if available
    class_weights = config.get("class_weights", None)
    
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights
    )
    
    # Print training info
    print("\n" + "="*70)
    print("TRAINING CONFIGURATION")
    print("="*70)
    print(f"Model: {model_name}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Batch size: {hyperparams.get('batch_size', 8)}")
    print(f"Epochs: {hyperparams.get('num_epochs', 12)}")
    print(f"Learning rate: {hyperparams.get('learning_rate', 5e-5)}")
    print(f"Output directory: {output_dir}")
    print("="*70)
    
    # Train
    print("\n[5/5] Starting training...")
    print("="*70)
    
    trainer.train()
    
    # Save final model
    print("\n" + "="*70)
    print("Saving final model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"✓ Model saved to: {output_dir}")
    
    # Evaluate
    print("\n" + "="*70)
    print("Final evaluation...")
    metrics = trainer.evaluate()
    print("Evaluation metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE! 🎉")
    print("="*70)
    print(f"\nModel saved to: {output_dir}")
    print("\nNext steps:")
    print("1. Test inference with different difficulty levels")
    print("2. Evaluate with BLEU/ROUGE metrics")
    print("3. Conduct human evaluation")
    print("4. Compare with baseline model")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="data/training_config.json",
                       help="Path to training configuration file")
    args = parser.parse_args()
    
    main(args.config)
