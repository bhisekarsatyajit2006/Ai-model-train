# prepare_data_gpt2.py
# Revised preparation script for Text Generation with GPT-2
# Modified to use the 'wikitext-2-raw-v1' dataset

### --- SECTION 1: Import Libraries ---
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer

### --- SECTION 2: Configuration ---
MODEL_NAME = "gpt2"  # The model we are using
DATASET_NAME = "wikitext"  # The name of the dataset on Hugging Face Hub
DATASET_CONFIG = "wikitext-2-raw-v1"  # The specific configuration of the dataset
TEXT_COLUMN = "text"  # This is the column name in the wikitext dataset

# Model context length. 1024 is the maximum for GPT-2.
BLOCK_SIZE = 512  # We can use a smaller value for faster training

### --- SECTION 3: Load the Dataset and Tokenizer ---
print("Loading dataset and tokenizer...")

# Load the wikitext dataset from the Hugging Face Hub with the specific configuration
raw_datasets = load_dataset(DATASET_NAME, DATASET_CONFIG)

print(f"Original dataset structure: {raw_datasets}")

# Let's use the built-in splits as they are (no need to concatenate)
# We'll use 'train' for training and 'validation' for validation
dataset = DatasetDict({
    'train': raw_datasets["train"],
    'validation': raw_datasets["validation"]  # Just use the validation set as-is
})

print(f"New dataset structure: {dataset}")
print(f"Features: {dataset['train'].features}")

# Let's look at a few examples to understand the data
print("\nFirst few training examples:")
for i in range(2):  # Print 2 examples
    print(f"Example {i}:")
    print(f"  Text: {dataset['train'][i][TEXT_COLUMN]}")
    print()

# Load the GPT-2 tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# Set a padding token. GPT-2 doesn't have one by default, we'll use the EOS token.
tokenizer.pad_token = tokenizer.eos_token

### --- SECTION 4: Tokenization Function ---
def tokenize_function(examples):
    # Tokenize the text. We do NOT pad here.
    # We return a list of token IDs for each example.
    tokenized_output = tokenizer(
        examples["text"],
        truncation=True,
        max_length=BLOCK_SIZE,
        return_overflowing_tokens=False,  # We will handle splitting ourselves
    )
    return tokenized_output

print("Tokenizing dataset. This might take a minute...")
# Apply the tokenization function to the dataset
tokenized_datasets = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset["train"].column_names  # Remove the original text column
)

### --- SECTION 5: Group Texts into Blocks of Fixed Length ---
# This function will concatenate all texts from our dataset and split them into chunks of BLOCK_SIZE.
def group_texts(examples):
    # Concatenate all texts from the batch.
    concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
    total_length = len(concatenated_examples[list(examples.keys())[0]])

    # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can customize this part.
    if total_length >= BLOCK_SIZE:
        total_length = (total_length // BLOCK_SIZE) * BLOCK_SIZE
    # Split by chunks of BLOCK_SIZE.
    result = {
        k: [t[i : i + BLOCK_SIZE] for i in range(0, total_length, BLOCK_SIZE)]
        for k, t in concatenated_examples.items()
    }
    # For causal language modeling, the labels are the same as the input_ids.
    result["labels"] = result["input_ids"].copy()
    return result

print("Grouping texts into blocks...")
# Apply the grouping function to create our final training samples
lm_datasets = tokenized_datasets.map(
    group_texts,
    batched=True,
)

print(f"Final dataset structure: {lm_datasets}")
print(f"Number of training samples: {len(lm_datasets['train'])}")
print(f"Number of validation samples: {len(lm_datasets['validation'])}")

# Let's see what one prepared example looks like
print("\nFirst training example (input_ids):")
print(lm_datasets['train'][0]['input_ids'])
print("\nDecoded text from this example:")
print(tokenizer.decode(lm_datasets['train'][0]['input_ids']))

print("\n✅ Data preparation for GPT-2 complete! The dataset is now ready for training.")

print("\n✅ Data preparation for GPT-2 complete! The dataset is now ready for training.")

# Save the processed datasets to disk for the training script
lm_datasets.save_to_disk("./final_datasets")