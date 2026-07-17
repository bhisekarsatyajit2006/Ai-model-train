# gradio_app.py
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained("./gpt2-wikitext-finetuned")
tokenizer = AutoTokenizer.from_pretrained("./gpt2-wikitext-finetuned")
tokenizer.pad_token = tokenizer.eos_token

def generate_text(prompt, max_length=150):
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=len(input_ids[0]) + max_length,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(output[0][len(input_ids[0]):], skip_special_tokens=True)
    return generated_text

# Create interface
iface = gr.Interface(
    fn=generate_text,
    inputs=[
        gr.Textbox(label="Enter prompt", lines=2),
        gr.Slider(50, 500, value=150, label="Text length")
    ],
    outputs=gr.Textbox(label="Generated Text", lines=5),
    title="Wikipedia AI Text Generator"
)

iface.launch()