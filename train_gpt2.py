# train_gpt2.py
# Script to fine-tune the GPT-2 model on our prepared dataset

### --- SECTION 1: Import Libraries ---
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_from_disk  # To load our prepared dataset
import os

### --- SECTION 2: Configuration ---
# Model and Data Paths
MODEL_NAME = "gpt2"
DATASET_PATH = "./final_datasets"  # Path where our prepared dataset was saved
OUTPUT_DIR = "./gpt2-wikitext-finetuned"  # Directory where the trained model will be saved

# Training Parameters
TRAINING_EPOCHS = 3  # Number of times to loop through the entire training dataset
PER_DEVICE_TRAIN_BATCH_SIZE = 4  # Smaller batch size to avoid memory issues
PER_DEVICE_EVAL_BATCH_SIZE = 4
LOGGING_STEPS = 500  # Log progress every 500 steps
SAVE_STEPS = 1000  # Save a checkpoint every 1000 steps
EVALUATION_STRATEGY = "steps"  # Evaluate the model periodically during training

### --- SECTION 3: Load the Model and Prepared Data ---
print("Loading model and dataset...")

# Load the pre-trained GPT-2 model for Causal Language Modeling
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Load the tokenized and grouped dataset we prepared earlier
train_dataset = load_from_disk(os.path.join(DATASET_PATH, 'train'))
eval_dataset = load_from_disk(os.path.join(DATASET_PATH, 'validation'))

print(f"Model loaded: {MODEL_NAME}")
print(f"Training samples: {len(train_dataset)}")
print(f"Evaluation samples: {len(eval_dataset)}")

### --- SECTION 4: Set Up Training Arguments ---
# These arguments control the training process
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,          # Where to save the model checkpoints
    overwrite_output_dir=True,      # Overwrite the output directory if it exists
    num_train_epochs=TRAINING_EPOCHS,
    per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    eval_strategy=EVALUATION_STRATEGY,  # Changed from evaluation_strategy to eval_strategy
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    save_total_limit=2,              # Only keep the last 2 checkpoints to save space
    prediction_loss_only=True,       # Only compute loss during evaluation (faster)
    load_best_model_at_end=True,     # Load the best model at the end of training
)

### --- SECTION 5: Create the Trainer ---
# The Trainer class handles the training loop
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)

### --- SECTION 6: Start Training! ---
print("Starting training... This will take a while!")
train_result = trainer.train()

### --- SECTION 7: Save the Final Model ---
print("Training finished! Saving the final model...")
trainer.save_model()  # Saves the final model to OUTPUT_DIR
trainer.save_state()  # Saves the training state

# Print some final metrics
print(f"Training completed. Final loss: {train_result.metrics['train_loss']:.3f}")
print(f"Model saved to: {OUTPUT_DIR}")