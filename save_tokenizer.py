# save_tokenizer.py
from transformers import AutoTokenizer

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Set pad token
tokenizer.pad_token = tokenizer.eos_token

# Save the tokenizer to your model directory
tokenizer.save_pretrained("./gpt2-wikitext-finetuned")

print("Tokenizer saved successfully to ./gpt2-wikitext-finetuned/")