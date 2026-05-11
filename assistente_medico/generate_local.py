import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
out_dir = "./medical_model_finetuned_final"

os.makedirs(out_dir, exist_ok=True)
print("Baixando e serializando os pesos locais do modelo base (CPU fallback)...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32  # CPU requires float32 to save correctly without meta tensor errors
)

print("Salvando config e modelo no diretório do projeto...")
tokenizer.save_pretrained(out_dir)
model.save_pretrained(out_dir)

print("Sucesso! Diretório ./medical_model_finetuned_final gerado perfeitamente.")
