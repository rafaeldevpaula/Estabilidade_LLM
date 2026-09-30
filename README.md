# Estabilidade LLM

Projeto de experimentação com modelos de linguagem OLMo, dados Dolma e perguntas factuais do SQuAD. O repositório inclui scripts para preparar dados, treinar o modelo, gerar respostas e contar tokens.

## Estrutura principal

- `download_data.py`: baixa amostras do Dolma usando o Hugging Face Hub.
- `treinar_olmo_v2.py`: treina ou continua o modelo com arquivos de texto do Dolma.
- `main.py`: carrega `olmo_dolma_480m` e gera uma resposta para um prompt.
- `treinamento_perguntas.py`: carrega 500 perguntas do SQuAD, treina respostas curtas e testa paráfrases preenchidas no JSON.
- `squad_perguntas_treinamento.json`: perguntas, respostas esperadas e até cinco paráfrases por pergunta.
- `verificador_tokens.py`: conta tokens nos arquivos do Dolma e informa o vocabulário e os tokens registrados do modelo.

## Requisitos

- Python 3.10 ou superior
- PyTorch
- Transformers
- Datasets
- Hugging Face Hub
- python-dotenv
- GPU NVIDIA recomendada para treinamento

Instale as dependências principais:

```powershell
pip install torch transformers datasets huggingface_hub python-dotenv numpy
```

## Token do Hugging Face

`download_data.py` exige um token do Hugging Face. Crie um arquivo `.env` na raiz do projeto:

```env
HF_TOKEN=seu_token_do_huggingface
```

Não publique esse arquivo. Ele já está incluído no `.gitignore`.

## Modelo local

O modelo principal esperado pelos scripts fica em:

```text
olmo_dolma_480m/
```

Os arquivos de pesos são grandes e estão excluídos do Git pelo `.gitignore`. Portanto, cada máquina precisa ter o modelo localmente ou usar um caminho alternativo nos scripts.

## Preparar dados Dolma

Para baixar um novo lote de dados:

```powershell
python download_data.py
```

Os arquivos serão salvos em `dolma_tokens/`. O script usa o token definido em `.env` e mantém um manifesto para evitar repetir URLs já utilizadas.

## Treinar com Dolma

```powershell
python treinar_olmo_v2.py
```

O treinamento usa os arquivos disponíveis em `dolma_tokens/` e salva o modelo em `olmo_dolma_480m/`. O estado do treinamento é registrado em `treinamento_estado.json`.

## Treinar com perguntas do SQuAD

O script baixa o SQuAD v1.1 do Hugging Face e seleciona 500 perguntas com respostas de até três palavras:

```powershell
python treinamento_perguntas.py
```

O modelo treinado é salvo em `olmo_squad/`.

Antes ou depois de executar o treinamento, edite `squad_perguntas_treinamento.json` e preencha os cinco campos `paraphrases` de cada questão. Depois do treinamento, o script consulta as paráfrases preenchidas e mostra a resposta gerada e o gabarito.

## Gerar uma resposta

```powershell
python main.py
```

Esse comando usa o modelo em `olmo_dolma_480m/` e executa o prompt definido em `main.py`.

## Contar tokens

Para contar os tokens de todos os arquivos `.txt` do Dolma:

```powershell
python verificador_tokens.py
```

Para verificar apenas um arquivo:

```powershell
python verificador_tokens.py --max-files 1
```

Também é possível indicar outro modelo ou diretório de dados:

```powershell
python verificador_tokens.py --model ./olmo_dolma_480m --dataset-dir ./dolma_tokens
```

O verificador informa:

- tamanho do vocabulário do tokenizer;
- quantidade de tokens registrada no estado do treinamento;
- tokens contados em cada arquivo;
- total de tokens processados.

## Arquivos que não devem ser publicados

Modelos, checkpoints e arquivos grandes não devem ser enviados ao GitHub. O `.gitignore` exclui pesos, checkpoints, dados Dolma e caches locais. O código e o JSON de perguntas permanecem versionáveis.

## Observação experimental

O treinamento com perguntas é diferente do experimento de inferência sem ajuste fino descrito no projeto científico. Resultados de treinamento e resultados de estabilidade semântica devem ser analisados como condições experimentais distintas.
