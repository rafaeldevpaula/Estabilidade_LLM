import json
import os
import re
import csv
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PASTA_MODELOS = "./modelos/experimentos/learning_rate"
ARQUIVO_MODELOS = os.path.join(PASTA_MODELOS, "modelos_gerados.json")
ARQUIVO_TESTES = "./dados/squad/parafrases_teste.json"
PASTA_RESULTADOS = "./resultados/learning_rate"
ARQUIVO_RESULTADOS = os.path.join(PASTA_RESULTADOS, "comparacao_acertos_erros.csv")
ARQUIVO_JSON = os.path.join(PASTA_RESULTADOS, "comparacao_acertos_erros.json")
ARQUIVO_GRAFICO = os.path.join(PASTA_RESULTADOS, "comparacao_acertos_erros.png")
ARQUIVO_ROC_JSON = os.path.join(PASTA_RESULTADOS, "curva_roc.json")
ARQUIVO_ROC_GRAFICO = os.path.join(PASTA_RESULTADOS, "curva_roc.png")
MAX_TOKENS_RESPOSTA = 4


def carregar_testes() -> list[dict[str, str]]:
	with open(ARQUIVO_TESTES, "r", encoding="utf-8-sig") as arquivo:
		lista = json.load(arquivo)

	return [
		{
			"pergunta": item["question"],
			"resposta_esperada": item["answer"],
		}
		for item in lista
		if item["question"].strip()
	]


def normalizar_resposta(resposta: str) -> str:
	resposta = resposta.split("Answer:", maxsplit=1)[0]
	resposta = re.sub(r"[^\w\s]", " ", resposta.casefold())
	return " ".join(resposta.split())


def resposta_correta(resposta_gerada: str, resposta_esperada: str) -> bool:
	gerada = normalizar_resposta(resposta_gerada)
	esperada = normalizar_resposta(resposta_esperada)
	if not gerada or not esperada:
		return False
	
	return esperada == gerada or re.search(
		rf"(?<!\w){re.escape(esperada)}(?!\w)", gerada
	) is not None


def confianca_resposta_esperada(model, tokenizer, prompt: str, resposta: str) -> float:
	texto_completo = f"{prompt} {resposta}"
	ids_prompt = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
	ids_completos = tokenizer(texto_completo, return_tensors="pt")["input_ids"][0]
	ids_completos = ids_completos.to(model.device)

	with torch.no_grad():
		logits = model(input_ids=ids_completos.unsqueeze(0)).logits[0]

	inicio_resposta = len(ids_prompt)
	fim_resposta = len(ids_completos)
	if inicio_resposta >= fim_resposta:
		return 0.0

	log_probabilidades = torch.log_softmax(logits[:-1], dim=-1)
	tokens_resposta = ids_completos[inicio_resposta:fim_resposta]
	posicoes = torch.arange(inicio_resposta - 1, fim_resposta - 1, device=model.device)
	log_probabilidades_resposta = log_probabilidades[posicoes, tokens_resposta]
	return float(log_probabilidades_resposta.mean().item())


def calcular_curva_roc(
	escores: list[float], rotulos: list[int]
) -> tuple[list[float], list[float], float]:
	limiares = sorted(set(escores), reverse=True)
	limiares = [float("inf"), *limiares, float("-inf")]
	tpr = []
	fpr = []
	positivos = sum(rotulos)
	negativos = len(rotulos) - positivos

	for limiar in limiares:
		predicoes = [escore >= limiar for escore in escores]
		verdadeiros_positivos = sum(
			predicao and rotulo == 1
			for predicao, rotulo in zip(predicoes, rotulos)
		)
		falsos_positivos = sum(
			predicao and rotulo == 0
			for predicao, rotulo in zip(predicoes, rotulos)
		)
		tpr.append(verdadeiros_positivos / positivos if positivos else 0.0)
		fpr.append(falsos_positivos / negativos if negativos else 0.0)

	auc = sum(
		(fpr[indice] - fpr[indice - 1])
		* (tpr[indice] + tpr[indice - 1])
		/ 2
		for indice in range(1, len(fpr))
	)
	return fpr, tpr, auc


def testar_parafrases(
	model,
	tokenizer,
	testes: list[dict[str, str]],
	nome_modelo: str,
	dados_roc: list[dict[str, object]] | None = None,
) -> dict[str, int | float | str]:
	model.eval()
	print(f"\nTestando o modelo '{nome_modelo}'...\n")
	acertos = 0
	escores = []
	rotulos = []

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
		resposta = resposta_completa or "(sem resposta)"
		acertou = resposta_correta(
			resposta, item["resposta_esperada"]
		)
		escore = confianca_resposta_esperada(
			model, tokenizer, prompt, item["resposta_esperada"]
		)
		escores.append(escore)
		rotulos.append(int(acertou))
		if acertou:
			acertos += 1
		print(f"Question: {item['pergunta']}")
		print(f"Model answer: {resposta}")
		print(f"Expected answer: {item['resposta_esperada']}\n")

	erros = len(testes) - acertos
	percentual = (acertos / len(testes) * 100) if testes else 0
	fpr, tpr, auc = calcular_curva_roc(escores, rotulos)
	if dados_roc is not None:
		dados_roc.append(
			{
				"modelo": nome_modelo,
				"fpr": fpr,
				"tpr": tpr,
				"auc": round(auc, 6),
			}
		)
	print("Resumo do teste:")
	print(f"Acertos: {acertos}")
	print(f"Erros: {erros}")
	print(f"Precisao: {percentual:.2f}%")
	print(f"AUC ROC: {auc:.4f}")
	return {
		"modelo": nome_modelo,
		"total_testes": len(testes),
		"acertos": acertos,
		"erros": erros,
		"precisao": round(percentual, 2),
		"auc_roc": round(auc, 6),
	}


def salvar_resultados(resultados: list[dict[str, int | float | str]]) -> None:
	Path(PASTA_RESULTADOS).mkdir(parents=True, exist_ok=True)
	campos = ["modelo", "total_testes", "acertos", "erros", "precisao", "auc_roc"]

	with open(ARQUIVO_RESULTADOS, "w", newline="", encoding="utf-8") as arquivo:
		escritor = csv.DictWriter(arquivo, fieldnames=campos)
		escritor.writeheader()
		escritor.writerows(resultados)

	with open(ARQUIVO_JSON, "w", encoding="utf-8") as arquivo:
		json.dump(resultados, arquivo, ensure_ascii=False, indent=2)

	print(f"Resultados da avaliacao salvos em: {ARQUIVO_RESULTADOS}")
	print(f"Resultados da avaliacao salvos em: {ARQUIVO_JSON}")


def salvar_resultados_roc(dados_roc: list[dict[str, object]]) -> None:
	Path(PASTA_RESULTADOS).mkdir(parents=True, exist_ok=True)
	with open(ARQUIVO_ROC_JSON, "w", encoding="utf-8") as arquivo:
		json.dump(dados_roc, arquivo, ensure_ascii=False, indent=2)
	print(f"Resultados da curva ROC salvos em: {ARQUIVO_ROC_JSON}")


def gerar_grafico_roc(dados_roc: list[dict[str, object]]) -> None:
	try:
		import matplotlib
		matplotlib.use("Agg")
		import matplotlib.pyplot as plt
	except ImportError:
		print("matplotlib nao encontrado. Pulei a geracao da curva ROC.")
		return

	if not dados_roc:
		return

	fig, eixo = plt.subplots(figsize=(8, 7))
	for resultado in dados_roc:
		fpr = [float(valor) for valor in resultado["fpr"]]
		tpr = [float(valor) for valor in resultado["tpr"]]
		eixo.plot(
			fpr,
			tpr,
			linewidth=2,
			label=f"{resultado['modelo']} (AUC={resultado['auc']:.3f})",
		)
	eixo.plot([0, 1], [0, 1], "--", color="gray", label="Aleatorio")
	eixo.set_xlabel("Taxa de falsos positivos (FPR)")
	eixo.set_ylabel("Taxa de verdadeiros positivos (TPR)")
	eixo.set_title("Curva ROC por modelo")
	eixo.set_xlim(0, 1)
	eixo.set_ylim(0, 1)
	eixo.grid(linestyle="--", alpha=0.3)
	eixo.legend(loc="lower right")
	fig.tight_layout()
	fig.savefig(ARQUIVO_ROC_GRAFICO, dpi=200)
	print(f"Grafico ROC salvo em: {ARQUIVO_ROC_GRAFICO}")


def gerar_grafico(resultados: list[dict[str, int | float | str]]) -> None:
	try:
		import matplotlib
		matplotlib.use("Agg")
		import matplotlib.pyplot as plt
	except ImportError:
		print(
			"matplotlib nao encontrado. Instale com "
			"'py -3 -m pip install matplotlib' para gerar o grafico."
		)
		return

	if not resultados:
		return

	nomes = [str(item["modelo"]) for item in resultados]
	acertos = [int(item["acertos"]) for item in resultados]
	erros = [int(item["erros"]) for item in resultados]
	precisoes = [float(item["precisao"]) for item in resultados]
	posicoes = list(range(len(nomes)))
	largura = 0.35

	fig, eixo_acertos = plt.subplots(figsize=(12, 7))
	eixo_acertos.bar(
		[posicao - largura / 2 for posicao in posicoes],
		acertos,
		largura,
		label="Acertos",
		color="#2ca02c",
	)
	eixo_acertos.bar(
		[posicao + largura / 2 for posicao in posicoes],
		erros,
		largura,
		label="Erros",
		color="#d62728",
	)
	eixo_acertos.set_xlabel("Modelo / configuracao")
	eixo_acertos.set_ylabel("Quantidade de respostas")
	eixo_acertos.set_xticks(posicoes)
	eixo_acertos.set_xticklabels(nomes, rotation=25, ha="right")
	eixo_acertos.set_title("Comparacao de acertos e erros nas parafrases")
	eixo_acertos.grid(axis="y", linestyle="--", alpha=0.3)
	eixo_acertos.legend(loc="upper left")

	eixo_precisao = eixo_acertos.twinx()
	eixo_precisao.plot(
		posicoes,
		precisoes,
		color="#1f77b4",
		marker="o",
		linewidth=2,
		label="Precisao (%)",
	)
	eixo_precisao.set_ylabel("Precisao (%)")
	eixo_precisao.set_ylim(0, 100)

	fig.tight_layout()
	fig.savefig(ARQUIVO_GRAFICO, dpi=200)
	print(f"Grafico de avaliacao salvo em: {ARQUIVO_GRAFICO}")


def localizar_modelos() -> list[Path]:
	pasta = Path(PASTA_MODELOS)
	if not pasta.exists():
		raise FileNotFoundError(
			f"Pasta de modelos nao encontrada em '{PASTA_MODELOS}'. "
			"Execute treinamento_perguntas.py primeiro."
		)

	if os.path.exists(ARQUIVO_MODELOS):
		with open(ARQUIVO_MODELOS, "r", encoding="utf-8") as arquivo:
			modelos_registrados = json.load(arquivo)
		modelos = [
			Path(item["caminho"])
			for item in modelos_registrados
			if (Path(item["caminho"]) / "config.json").exists()
		]
	else:
		modelos = sorted(
			caminho for caminho in pasta.iterdir()
			if caminho.is_dir() and (caminho / "config.json").exists()
		)
	if not modelos:
		raise FileNotFoundError(
			f"Nenhum modelo com config.json foi encontrado em '{PASTA_MODELOS}'."
		)
	return modelos


def main() -> None:
	if hasattr(sys.stdout, "reconfigure"):
		sys.stdout.reconfigure(encoding="utf-8", errors="replace")
	if hasattr(sys.stderr, "reconfigure"):
		sys.stderr.reconfigure(encoding="utf-8", errors="replace")

	if not os.path.exists(ARQUIVO_TESTES):
		raise FileNotFoundError(
			f"Arquivo de testes nao encontrado em '{ARQUIVO_TESTES}'."
		)

	testes = carregar_testes()
	resultados = []
	dados_roc = []
	for caminho_modelo in localizar_modelos():
		nome_modelo = caminho_modelo.name
		print(f"Carregando modelo treinado de: {caminho_modelo}")
		tokenizer = AutoTokenizer.from_pretrained(
			str(caminho_modelo), trust_remote_code=True
		)
		model = AutoModelForCausalLM.from_pretrained(
			str(caminho_modelo), trust_remote_code=True
		)

		if tokenizer.pad_token is None:
			tokenizer.pad_token = tokenizer.eos_token
		model.config.pad_token_id = tokenizer.pad_token_id

		resultados.append(
			testar_parafrases(model, tokenizer, testes, nome_modelo, dados_roc)
		)
		del model
		if torch.cuda.is_available():
			torch.cuda.empty_cache()

	salvar_resultados(resultados)
	gerar_grafico(resultados)
	salvar_resultados_roc(dados_roc)
	gerar_grafico_roc(dados_roc)


if __name__ == "__main__":
	main()
