# test_model.py
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load your fine-tuned model
model = AutoModelForCausalLM.from_pretrained("./gpt2-wikitext-finetuned")
tokenizer = AutoTokenizer.from_pretrained("./gpt2-wikitext-finetuned")

# Generate text
prompt = "The history of artificial intelligence"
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