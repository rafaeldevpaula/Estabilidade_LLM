from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

caminho_modelo = "olmo_dolma_1b"

print("Carregando o modelo e o tokenizador...")
tokenizer = AutoTokenizer.from_pretrained(caminho_modelo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(caminho_modelo, trust_remote_code=True)

prompt = "Question: What is the capital of France?\nAnswer:"
inputs = tokenizer(prompt, return_tensors="pt")

print("Gerando texto...")
outputs = model.generate(
    **inputs,
    max_new_tokens=8,
    do_sample=False,
    pad_token_id=tokenizer.pad_token_id,
)

novos_tokens = outputs[0, inputs["input_ids"].shape[1]:]
resultado = tokenizer.decode(novos_tokens, skip_special_tokens=True)
print("\n--- Resultado ---")
print(resultado)