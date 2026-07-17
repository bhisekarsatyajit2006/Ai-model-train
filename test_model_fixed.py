# test_model_fixed.py
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the original GPT-2 tokenizer but YOUR fine-tuned model weights
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("./gpt2-wikitext-finetuned")

# Set padding token
tokenizer.pad_token = tokenizer.eos_token

# Generate text
prompt = "Quantum physics is"
input_ids = tokenizer.encode(prompt, return_tensors='pt')

# Generate text
output = model.generate(
    input_ids,
    max_length=100,
    num_return_sequences=1,
    temperature=0.7,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print(generated_text)