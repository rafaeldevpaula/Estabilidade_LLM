"""Carrega o modelo treinado, responde às perguntas e conta os acertos."""

import json
import re
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


RAIZ = Path(__file__).resolve().parent
MODELO = RAIZ / "modelos/experimentos/learning_rate/20_epocas_lr_1e-4"
LIMITE_QUESTOES = 5
TAMANHO_LOTE = 16
PASTA_RESULTADOS = RAIZ / "resultados"
PROMPT = (
    "Give only the short factual answer.\n"
    "Question: What is the chemical symbol for gold?\nAnswer: Au\n"
    "Question: Which country is Kyoto in?\nAnswer: Japan\n"
    "Question: {pergunta}\nAnswer:"
)
PARADAS = ["\n", "Question:", "Answer:"]
NUMEROS = {
    nome: str(numero)
    for numero, nome in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}


def carregar_perguntas():
    pasta = RAIZ / "dados/squad"
    originais = json.loads((pasta / "questoes_projeto.json").read_text(encoding="utf-8-sig"))
    parafrases = json.loads((pasta / "parafrases_projeto.json").read_text(encoding="utf-8-sig"))

    por_id = defaultdict(list)
    for variante in parafrases:
        por_id[variante["id"]].append(variante)

    perguntas = []
    for original in originais[:LIMITE_QUESTOES]:
        variantes = por_id[original["id"]]
        if len(variantes) != 5:
            raise ValueError(f"A questão {original['id']} precisa de cinco paráfrases.")
        for versao, item in enumerate([original, *variantes]):
            if item["answer"].strip() != original["answer"].strip():
                raise ValueError(f"Gabarito divergente na questão {original['id']}.")
            perguntas.append({
                "questao_id": original["id"],
                "versao": versao,
                "pergunta": item["question"].strip(),
                "gabarito": original["answer"].strip(),
            })
    return perguntas


def normalizar(texto):
    texto = unicodedata.normalize("NFKC", texto).casefold()
    texto = texto.translate(str.maketrans("−–—", "---"))
    # Retira separadores de milhar e mantém sinais, decimais e unidades.
    texto = re.sub(r"\b\d{1,3}(?:,\d{3})+(?![\d,])", lambda n: n[0].replace(",", ""), texto)
    texto = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", texto)
    texto = re.sub(r"[^\w\s.,%$°€£+/\-]", " ", texto)
    texto = " ".join(texto.split())
    return NUMEROS.get(texto, texto)


def corrigir(item, resposta):
    # Se o modelo começar outra pergunta ou resposta, usa o trecho anterior.
    curta = re.split(r"\b(?:question|answer)\s*:|[\r\n]", resposta, maxsplit=1, flags=re.IGNORECASE)[0]
    normalizada = normalizar(curta)
    gabarito = normalizar(item["gabarito"])
    item["resposta_bruta"] = resposta
    item["resposta_normalizada"] = normalizada
    item["acertou"] = bool(gabarito) and normalizada == gabarito
    # Uma coincidência parcial fica disponível para revisão manual.
    item["revisar"] = bool(gabarito) and not item["acertou"] and (
        f" {gabarito} " in f" {normalizada} "
    )


def main():
    perguntas = carregar_perguntas()
    if not perguntas:
        raise ValueError("Nenhuma pergunta selecionada. Confira LIMITE_QUESTOES.")

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODELO, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        # Usa o marcador de fim de texto para preencher as perguntas mais curtas.
        tokenizer.pad_token = tokenizer.eos_token
    modelo = AutoModelForCausalLM.from_pretrained(MODELO, local_files_only=True).to(dispositivo).eval()

    # Só as perguntas vão para o modelo. O gabarito é usado na correção.
    with torch.inference_mode():
        for inicio in range(0, len(perguntas), TAMANHO_LOTE):
            lote = perguntas[inicio:inicio + TAMANHO_LOTE]
            prompts = [PROMPT.format(pergunta=item["pergunta"]) for item in lote]
            entradas = tokenizer(prompts, padding=True, return_tensors="pt").to(dispositivo)
            geradas = modelo.generate(
                **entradas, max_new_tokens=16, do_sample=False,
                stop_strings=PARADAS, tokenizer=tokenizer, pad_token_id=tokenizer.pad_token_id,
            )
            # A saída inclui o enunciado. Retira essa parte e decodifica só a resposta.
            novos_tokens = geradas[:, entradas["input_ids"].shape[1]:]
            for item, resposta in zip(lote, tokenizer.batch_decode(novos_tokens, skip_special_tokens=True), strict=True):
                corrigir(item, resposta)
            print(f"{inicio + len(lote)}/{len(perguntas)} respostas", flush=True)

    resumo = {}
    for nome, grupo in (
        ("parafrases", [q for q in perguntas if q["versao"] > 0]),
        ("originais", [q for q in perguntas if q["versao"] == 0]),
    ):
        acertos = sum(q["acertou"] for q in grupo)
        acuracia = acertos / len(grupo)
        resumo[nome] = {"acertos": acertos, "total": len(grupo), "acuracia": acuracia}
        print(f"{nome.capitalize()} — {acertos}/{len(grupo)} acertos ({acuracia:.1%})")

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    momento = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    saida = PASTA_RESULTADOS / f"respostas_{momento}.json"
    resultado = {
        "configuracao": {
            "modelo": str(MODELO), "prompt": PROMPT, "dispositivo": dispositivo,
            "max_new_tokens": 16, "do_sample": False, "paradas": PARADAS,
        },
        "resumo": resumo,
        "respostas": perguntas,
    }
    with saida.open("x", encoding="utf-8") as arquivo:
        json.dump(resultado, arquivo, ensure_ascii=False, indent=2)
    print(f"Resultado salvo em {saida}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("Rode sem argumentos. Ajuste MODELO e LIMITE_QUESTOES no topo do arquivo.")
    main()
