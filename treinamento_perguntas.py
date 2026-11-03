import csv
import json
import os
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from transformers import (
	AutoModelForCausalLM,
	AutoTokenizer,
	DataCollatorForLanguageModeling,
	Trainer,
	TrainingArguments,
)

from testar_parafrases import (
	carregar_testes,
	gerar_grafico as gerar_grafico_parafrases,
	gerar_grafico_roc,
	salvar_resultados as salvar_resultados_parafrases,
	salvar_resultados_roc,
	testar_parafrases,
)


MODELO_BASE = "./modelos/base/olmo_dolma_480m"
PASTA_SAIDA = "./modelos/experimentos/learning_rate"
TAMANHO_MAXIMO = 128
MAX_TOKENS_RESPOSTA = 4
NUMERO_PERGUNTAS = 500
ARQUIVO_PERGUNTAS = "./dados/squad/perguntas_treinamento.json"
PASTA_RESULTADOS = "./resultados/learning_rate"
ARQUIVO_CSV_RESULTADOS = os.path.join(PASTA_RESULTADOS, "comparacao_resultados.csv")
ARQUIVO_JSON_RESULTADOS = os.path.join(PASTA_RESULTADOS, "comparacao_resultados.json")
ARQUIVO_MODELOS = os.path.join(PASTA_SAIDA, "modelos_gerados.json")


def gerar_cenarios() -> list[dict[str, float | int | str]]:
	return [
		{
			"nome": "20_epocas_lr_1e-5",
			"epocas": 20,
			"learning_rate": 1e-5,
			"per_device_train_batch_size": 2,
			"weight_decay": 0.01,
			"gradient_accumulation_steps": 1,
		},
		{
			"nome": "20_epocas_lr_5e-5",
			"epocas": 20,
			"learning_rate": 5e-5,
			"per_device_train_batch_size": 2,
			"weight_decay": 0.01,
			"gradient_accumulation_steps": 1,
		},
		{
			"nome": "20_epocas_lr_1e-4",
			"epocas": 20,
			"learning_rate": 1e-4,
			"per_device_train_batch_size": 2,
			"weight_decay": 0.01,
			"gradient_accumulation_steps": 1,
		},
	]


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
	lista = [
		{
			"id": indice,
			"question": item["pergunta"],
			"answer": item["resposta"],
		}
		for indice, item in enumerate(perguntas, start=1)
	]

	with open(ARQUIVO_PERGUNTAS, "w", encoding="utf-8") as arquivo:
		json.dump(lista, arquivo, ensure_ascii=False, indent=2)

	print(f"Lista de perguntas salva em: {ARQUIVO_PERGUNTAS}")


def formatar_exemplo(item: dict[str, str]) -> str:
	return f"Question: {item['pergunta']}\nAnswer: {item['resposta']}"


def extrair_loss_final(trainer: Trainer) -> float | None:
	for entrada in reversed(trainer.state.log_history):
		if "loss" in entrada and isinstance(entrada["loss"], (int, float)):
			return float(entrada["loss"])
	return None


def salvar_resultados_csv(resultados: list[dict[str, float | int | str]]) -> None:
	Path(PASTA_RESULTADOS).mkdir(parents=True, exist_ok=True)
	campos = [
		"nome",
		"epocas",
		"learning_rate",
		"per_device_train_batch_size",
		"weight_decay",
		"gradient_accumulation_steps",
		"loss_final",
		"total_steps",
	]
	with open(ARQUIVO_CSV_RESULTADOS, "w", newline="", encoding="utf-8") as csv_file:
		escritor = csv.DictWriter(csv_file, fieldnames=campos)
		escritor.writeheader()
		for item in resultados:
			escritor.writerow({campo: item.get(campo, "") for campo in campos})

	print(f"Resultados salvos em CSV em: {ARQUIVO_CSV_RESULTADOS}")


def salvar_resultados_json(resultados: list[dict[str, float | int | str]]) -> None:
	Path(PASTA_RESULTADOS).mkdir(parents=True, exist_ok=True)
	with open(ARQUIVO_JSON_RESULTADOS, "w", encoding="utf-8") as arquivo:
		json.dump(resultados, arquivo, ensure_ascii=False, indent=2)
	print(f"Resultados salvos em JSON em: {ARQUIVO_JSON_RESULTADOS}")


def gerar_grafico(resultados: list[dict[str, float | int | str]]) -> None:
	try:
		import matplotlib
		matplotlib.use("Agg")
		import matplotlib.pyplot as plt
	except ImportError:
		print("matplotlib nao encontrado. Pulei a geracao do grafico.")
		return

	if not resultados:
		print("Nenhum resultado para gerar grafico.")
		return

	Path(PASTA_RESULTADOS).mkdir(parents=True, exist_ok=True)
	fig, ax = plt.subplots(figsize=(10, 6))
	for item in resultados:
		ax.scatter(
			item["epocas"],
			item["loss_final"],
			s=60,
			label=str(item["nome"]),
		)
		ax.annotate(
			str(item["nome"]),
			(item["epocas"], item["loss_final"]),
			xytext=(6, 4),
			textcoords="offset points",
			fontsize=8,
		)

	ax.set_title("Comparacao de perda final por configuracao")
	ax.set_xlabel("Epocas")
	ax.set_ylabel("Loss final")
	ax.grid(True, linestyle="--", alpha=0.3)
	fig.tight_layout()
	arquivo_grafico = os.path.join(PASTA_RESULTADOS, "comparacao_experimentos.png")
	fig.savefig(arquivo_grafico, dpi=200)
	print(f"Grafico salvo em: {arquivo_grafico}")


def treinar_cenario(cenario: dict[str, float | int | str], perguntas: list[dict[str, str]]) -> dict[str, float | int | str]:
	print(f"\n=== Executando cenario: {cenario['nome']} ===")
	print(
		"Configuracao: epocas={epocas}, lr={lr}, batch={batch}, weight_decay={wd}".format(
			epocas=cenario["epocas"],
			lr=cenario["learning_rate"],
			batch=cenario["per_device_train_batch_size"],
			wd=cenario["weight_decay"],
		)
	)
	print(f"Carregando modelo e tokenizer de: {MODELO_BASE}")
	tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE, trust_remote_code=True)
	model = AutoModelForCausalLM.from_pretrained(MODELO_BASE, trust_remote_code=True)

	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token
	model.config.pad_token_id = tokenizer.pad_token_id

	dataset = Dataset.from_dict({"text": [formatar_exemplo(item) for item in perguntas]})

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
		output_dir=os.path.join(PASTA_SAIDA, str(cenario["nome"])),
		num_train_epochs=int(cenario["epocas"]),
		per_device_train_batch_size=int(cenario["per_device_train_batch_size"]),
		gradient_accumulation_steps=int(cenario["gradient_accumulation_steps"]),
		learning_rate=float(cenario["learning_rate"]),
		weight_decay=float(cenario["weight_decay"]),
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

	print(f"Treinando com {len(perguntas)} perguntas por {cenario['epocas']} epocas...")
	trainer.train()
	trainer.save_model(argumentos.output_dir)
	tokenizer.save_pretrained(argumentos.output_dir)

	loss_final = extrair_loss_final(trainer)
	resultado = {
		"nome": cenario["nome"],
		"epocas": int(cenario["epocas"]),
		"learning_rate": float(cenario["learning_rate"]),
		"per_device_train_batch_size": int(cenario["per_device_train_batch_size"]),
		"weight_decay": float(cenario["weight_decay"]),
		"gradient_accumulation_steps": int(cenario["gradient_accumulation_steps"]),
		"loss_final": loss_final if loss_final is not None else float("nan"),
		"total_steps": int(trainer.state.global_step),
	}

	print(
		"Resultado do cenario: "
		f"nome={resultado['nome']}, "
		f"epocas={resultado['epocas']}, "
		f"loss_final={resultado['loss_final']}, "
		f"total_steps={resultado['total_steps']}"
	)
	return resultado


def main() -> None:
	if not os.path.exists(os.path.join(MODELO_BASE, "config.json")):
		raise FileNotFoundError(
			f"Modelo nao encontrado em '{MODELO_BASE}'. "
			"Ajuste MODELO_BASE para o diretorio correto."
		)

	perguntas = carregar_perguntas_squad()
	salvar_lista_de_perguntas(perguntas)

	resultados = []
	modelos_gerados = []
	for cenario in gerar_cenarios():
		resultado = treinar_cenario(cenario, perguntas)
		resultados.append(resultado)
		modelos_gerados.append(
			{
				"nome": str(cenario["nome"]),
				"epocas": int(cenario["epocas"]),
				"caminho": os.path.join(
					PASTA_SAIDA, str(cenario["nome"])
				),
			}
		)
		Path(PASTA_SAIDA).mkdir(parents=True, exist_ok=True)
		with open(ARQUIVO_MODELOS, "w", encoding="utf-8") as arquivo:
			json.dump(modelos_gerados, arquivo, ensure_ascii=False, indent=2)

	salvar_resultados_csv(resultados)
	salvar_resultados_json(resultados)
	gerar_grafico(resultados)

	if resultados:
		melhor = min(resultados, key=lambda item: float(item["loss_final"]))
		print(f"Melhor perda final: {melhor['nome']} com loss={melhor['loss_final']}")

	# Avalia todos os modelos finais gerados com o conjunto separado de parafrases.
	testes_parafrases = carregar_testes()
	resultados_parafrases = []
	dados_roc = []
	for modelo_registrado in modelos_gerados:
		caminho_modelo = Path(str(modelo_registrado["caminho"]))
		nome_modelo = str(modelo_registrado["nome"])
		print(f"\nCarregando modelo para teste de parafrases: {caminho_modelo}")

		tokenizer = AutoTokenizer.from_pretrained(
			str(caminho_modelo), trust_remote_code=True
		)
		model = AutoModelForCausalLM.from_pretrained(
			str(caminho_modelo), trust_remote_code=True
		)

		if tokenizer.pad_token is None:
			tokenizer.pad_token = tokenizer.eos_token
		model.config.pad_token_id = tokenizer.pad_token_id

		resultados_parafrases.append(
			testar_parafrases(
				model,
				tokenizer,
				testes_parafrases,
				nome_modelo,
				dados_roc,
			)
		)
		del model
		if torch.cuda.is_available():
			torch.cuda.empty_cache()

	salvar_resultados_parafrases(resultados_parafrases)
	gerar_grafico_parafrases(resultados_parafrases)
	salvar_resultados_roc(dados_roc)
	gerar_grafico_roc(dados_roc)


if __name__ == "__main__":
	main()
