import torch
from transformers import AutoTokenizer, AutoModel
from transformers import AutoTokenizer, AutoModel

# Load multilingual BERT
model_name = "bert-base-multilingual-cased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Tamil sentence
tamil_text = "வணக்கம்! நீங்கள் எப்படி இருக்கிறீர்கள்?"

# Tokenize Tamil text
inputs = tokenizer(tamil_text, return_tensors="pt")

# Get model output
with torch.no_grad():
    outputs = model(**inputs)

print("\n===== MULTILINGUAL MODEL - TAMIL =====")
print("Tamil Sentence:", tamil_text)
print("Tokens:", tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))
print("Input IDs:", inputs["input_ids"])
print("Output Shape:", outputs.last_hidden_state.shape)
print("Tamil text processed successfully!")
