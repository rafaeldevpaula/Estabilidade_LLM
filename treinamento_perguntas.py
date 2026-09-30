import json
import os

import torch
from datasets import Dataset, load_dataset
from transformers import (
	AutoModelForCausalLM,
	AutoTokenizer,
	DataCollatorForLanguageModeling,
	Trainer,
	TrainingArguments,
)


MODELO_BASE = "./olmo_dolma_480m"
PASTA_SAIDA = "./olmo_squad"
EPOCAS = 5
TAMANHO_MAXIMO = 128
MAX_TOKENS_RESPOSTA = 4
NUMERO_PERGUNTAS = 500
ARQUIVO_PERGUNTAS = "./squad_perguntas_treinamento.json"


def carregar_perguntas_squad() -> list[dict[str, str]]:
	dataset = load_dataset("rajpurkar/squad", split="train")
	perguntas = []

	for item in dataset:
		resposta = item["answers"]["text"][0].strip()
		if resposta and len(resposta.split()) <= 3:
			perguntas.append(
				{
					"pergunta": item["question"].strip(),
					"resposta": resposta,
				}
			)
		if len(perguntas) == NUMERO_PERGUNTAS:
			break

	if not perguntas:
		raise ValueError("O SQuAD nao possui perguntas validas para treinamento.")

	return perguntas


def salvar_lista_de_perguntas(perguntas: list[dict[str, str]]) -> None:
	parafrases_existentes = {}
	if os.path.exists(ARQUIVO_PERGUNTAS):
		with open(ARQUIVO_PERGUNTAS, "r", encoding="utf-8") as arquivo:
			parafrases_existentes = {
				item["id"]: item.get("paraphrases", [])
				for item in json.load(arquivo)
			}

	lista = [
		{
			"id": indice,
			"question": item["pergunta"],
			"answer": item["resposta"],
			"paraphrases": parafrases_existentes.get(
				indice, ["", "", "", "", ""]
			),
		}
		for indice, item in enumerate(perguntas, start=1)
	]

	with open(ARQUIVO_PERGUNTAS, "w", encoding="utf-8") as arquivo:
		json.dump(lista, arquivo, ensure_ascii=False, indent=2)

	print(f"Lista de perguntas salva em: {ARQUIVO_PERGUNTAS}")


def carregar_testes_de_parafrases() -> list[dict[str, str]]:
	with open(ARQUIVO_PERGUNTAS, "r", encoding="utf-8") as arquivo:
		lista = json.load(arquivo)

	return [
		{
			"pergunta": parafrase,
			"resposta_esperada": item["answer"],
		}
		for item in lista
		for parafrase in item.get("paraphrases", [])
		if parafrase.strip()
	]


def formatar_exemplo(item: dict[str, str]) -> str:
	return f"Question: {item['pergunta']}\nAnswer: {item['resposta']}"


def testar_parafrases(model, tokenizer, testes: list[dict[str, str]]) -> None:
	model.eval()
	print("\nTestando perguntas parafraseadas...\n")

	for item in testes:
		prompt = f"Question: {item['pergunta']}\nAnswer:"
		entradas = tokenizer(prompt, return_tensors="pt").to(model.device)

		with torch.no_grad():
			gerado = model.generate(
				**entradas,
				max_new_tokens=MAX_TOKENS_RESPOSTA,
				do_sample=False,
				pad_token_id=tokenizer.pad_token_id,
			)

		resposta_completa = tokenizer.decode(
			gerado[0][entradas["input_ids"].shape[1] :],
			skip_special_tokens=True,
		).strip()
		resposta = resposta_completa.split()[0] if resposta_completa else ""
		print(f"Question: {item['pergunta']}")
		print(f"Model answer: {resposta}")
		print(f"Expected answer: {item['resposta_esperada']}\n")


def main() -> None:
	if not os.path.exists(os.path.join(MODELO_BASE, "config.json")):
		raise FileNotFoundError(
			f"Modelo nao encontrado em '{MODELO_BASE}'. "
			"Ajuste MODELO_BASE para o diretorio correto."
		)

	perguntas = carregar_perguntas_squad()
	salvar_lista_de_perguntas(perguntas)
	testes = carregar_testes_de_parafrases()

	print(f"Carregando modelo e tokenizer de: {MODELO_BASE}")
	tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE, trust_remote_code=True)
	model = AutoModelForCausalLM.from_pretrained(MODELO_BASE, trust_remote_code=True)

	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token
	model.config.pad_token_id = tokenizer.pad_token_id

	dataset = Dataset.from_dict(
		{"text": [formatar_exemplo(item) for item in perguntas]}
	)

	def tokenizar(exemplos: dict[str, list[str]]) -> dict[str, list[list[int]]]:
		return tokenizer(
			exemplos["text"],
			truncation=True,
			max_length=TAMANHO_MAXIMO,
		)

	dataset_tokenizado = dataset.map(
		tokenizar,
		batched=True,
		remove_columns=["text"],
		desc="Tokenizando perguntas",
	)

	argumentos = TrainingArguments(
		output_dir=PASTA_SAIDA,
		num_train_epochs=EPOCAS,
		per_device_train_batch_size=2,
		gradient_accumulation_steps=1,
		learning_rate=5e-5,
		weight_decay=0.01,
		logging_steps=1,
		save_strategy="epoch",
		save_total_limit=2,
		report_to="none",
		fp16=torch.cuda.is_available(),
		remove_unused_columns=False,
	)

	trainer = Trainer(
		model=model,
		args=argumentos,
		train_dataset=dataset_tokenizado,
		data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
	)

	print(f"Treinando com {len(perguntas)} perguntas do SQuAD por {EPOCAS} epocas...")
	trainer.train()
	trainer.save_model(PASTA_SAIDA)
	tokenizer.save_pretrained(PASTA_SAIDA)
	print(f"Modelo treinado salvo em: {PASTA_SAIDA}")
	if testes:
		testar_parafrases(model, tokenizer, testes)
	else:
		print("Nenhuma parafrase preenchida no arquivo de perguntas.")


if __name__ == "__main__":
	main()
