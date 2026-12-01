"""Treina uma cópia do OLMo para cada taxa de aprendizado."""

import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)


RAIZ = Path(__file__).resolve().parent
MODELO_BASE = RAIZ / "modelos/base/olmo_dolma_480m"
ARQUIVO_PERGUNTAS = RAIZ / "dados/squad/questoes_projeto.json"
PASTA_SAIDA = RAIZ / "modelos/experimentos/testeFinal"
TAXAS_APRENDIZADO = [5e-5, 1e-4]
EPOCAS = 20
TAMANHO_LOTE = 2


def preparar_exemplo(tokenizador, item):
    pergunta = item["question"].strip()
    resposta = item["answer"].strip()
    if not pergunta or not resposta:
        raise ValueError(f"Pergunta ou resposta vazia no item {item.get('id')}.")

    prompt = f"Question: {pergunta}\nAnswer:"
    inicio = tokenizador.encode(prompt, add_special_tokens=False)
    texto = tokenizador.encode(f"{prompt} {resposta}", add_special_tokens=False)
    if texto[:len(inicio)] != inicio or len(texto) == len(inicio):
        raise ValueError(f"Não foi possível separar a resposta no item {item.get('id')}.")

    # O marcador final ensina o modelo onde a resposta termina.
    tokens = texto + [tokenizador.eos_token_id]
    if len(tokens) > 128:
        raise ValueError(f"O item {item.get('id')} excede 128 tokens.")
    return {
        "input_ids": tokens,
        "attention_mask": [1] * len(tokens),
        # -100 faz o treino ignorar o enunciado ao calcular o erro.
        "labels": [-100] * len(inicio) + tokens[len(inicio):],
    }


def treinar(taxa, pasta, exemplos, tokenizador):
    modelo = AutoModelForCausalLM.from_pretrained(MODELO_BASE, local_files_only=True)
    modelo.generation_config.pad_token_id = tokenizador.pad_token_id
    modelo.generation_config.eos_token_id = tokenizador.eos_token_id
    treino = Trainer(
        model=modelo,
        args=TrainingArguments(
            output_dir=str(pasta),
            num_train_epochs=EPOCAS,
            per_device_train_batch_size=TAMANHO_LOTE,
            learning_rate=taxa,
            weight_decay=0.01,
            logging_strategy="epoch",
            save_strategy="no",
            report_to="none",
            fp16=torch.cuda.is_available(),
        ),
        train_dataset=exemplos,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizador),
    )
    print(f"Treinando {len(exemplos)} perguntas com taxa {taxa:g} por {EPOCAS} épocas.", flush=True)
    treino.train()
    treino.save_model(str(pasta))
    tokenizador.save_pretrained(pasta)
    print(f"Modelo salvo em {pasta}", flush=True)


def main():
    perguntas = json.loads(ARQUIVO_PERGUNTAS.read_text(encoding="utf-8-sig"))
    if not perguntas:
        raise ValueError("O JSON de treinamento está vazio.")

    tokenizador = AutoTokenizer.from_pretrained(MODELO_BASE, local_files_only=True)
    if tokenizador.eos_token_id is None:
        raise ValueError("O modelo precisa ter um marcador de fim de texto.")
    if tokenizador.pad_token is None:
        tokenizador.pad_token = tokenizador.eos_token
    exemplos = Dataset.from_list([preparar_exemplo(tokenizador, item) for item in perguntas])

    momento = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    rodada = PASTA_SAIDA / f"rodada_{momento}"
    rodada.mkdir(parents=True)
    for taxa in TAXAS_APRENDIZADO:
        treinar(taxa, rodada / f"lr_{taxa:g}", exemplos, tokenizador)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("Rode sem argumentos. As taxas ficam em TAXAS_APRENDIZADO no topo do arquivo.")
    main()
