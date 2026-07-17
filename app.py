# app.py
from flask import Flask, render_template, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

app = Flask(__name__)

# Load your fine-tuned model and tokenizer
print("Loading model...")
try:
    model = AutoModelForCausalLM.from_pretrained("./gpt2-wikitext-finetuned")
    
    # Try to load tokenizer from local directory first, then fall back to original GPT-2
    try:
        tokenizer = AutoTokenizer.from_pretrained("./gpt2-wikitext-finetuned")
    except:
        print("Local tokenizer not found, loading original GPT-2 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.save_pretrained("./gpt2-wikitext-finetuned")  # Save it for next time
    
    tokenizer.pad_token = tokenizer.eos_token
    print("Model and tokenizer loaded successfully!")
    
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    tokenizer = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate_text():
    if model is None or tokenizer is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded properly'
        })
    
    try:
        data = request.json
        prompt = data.get('prompt', '')
        max_length = data.get('max_length', 100)
        
        if not prompt:
            return jsonify({
                'success': False,
                'error': 'Prompt cannot be empty'
            })
        
        # Tokenize input
        input_ids = tokenizer.encode(prompt, return_tensors='pt')
        
        # Generate text
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_length=max_length + len(input_ids[0]),  # Add prompt length to max_length
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # Decode generated text (skip the prompt part)
        generated_text = tokenizer.decode(output[0][len(input_ids[0]):], skip_special_tokens=True)
        
        return jsonify({
            'success': True,
            'generated_text': generated_text,
            'prompt': prompt
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)