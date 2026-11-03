from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

caminho_modelo = "./modelos/base/olmo_dolma_480m"

print("Carregando o modelo e o tokenizador...")
tokenizer = AutoTokenizer.from_pretrained(caminho_modelo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(caminho_modelo, trust_remote_code=True)

prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt")

print("Gerando texto...")
outputs = model.generate(
    **inputs,
    max_new_tokens=32,
    do_sample=False,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
    pad_token_id=tokenizer.pad_token_id,
)

novos_tokens = outputs[0, inputs["input_ids"].shape[1]:]
resultado = tokenizer.decode(novos_tokens, skip_special_tokens=True)
print("\n--- Resultado ---")
print(resultado)