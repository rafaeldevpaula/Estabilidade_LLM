# Estabilidade LLM

Projeto de experimentação com modelos de linguagem OLMo, dados Dolma e perguntas factuais do SQuAD. O repositório inclui scripts para preparar dados, treinar o modelo, gerar respostas e contar tokens.

## Estrutura principal

- `dados/dolma/`: arquivos de texto e manifesto do Dolma.
- `dados/squad/`: perguntas de treinamento e paráfrases de teste.
- `modelos/base/`: modelos base e checkpoints do pré-treinamento.
- `modelos/experimentos/`: modelos gerados pelos experimentos ativos.
- `arquivo/experimentos_antigos/`: modelos de experimentos anteriores, preservados sem participar dos testes atuais.
- `resultados/`: métricas, gráficos e dados de cada rodada.
- `download_data.py`: baixa amostras do Dolma usando o Hugging Face Hub.
- `treinar_olmo_v2.py`: treina ou continua o modelo com arquivos de texto do Dolma.
- `main.py`: carrega `olmo_dolma_480m` e gera uma resposta para um prompt.
- `treinamento_perguntas.py`: carrega 500 perguntas do SQuAD, treina respostas curtas e salva o modelo.
- `testar_parafrases.py`: carrega o modelo treinado e testa as paráfrases separadamente.
- `verificador_tokens.py`: conta tokens nos arquivos do Dolma e informa o vocabulário e os tokens registrados do modelo.

Os scripts continuam na raiz para facilitar a execução, mas dados, modelos e resultados ficam separados por finalidade.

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
modelos/base/olmo_dolma_480m/
```

Os arquivos de pesos são grandes e estão excluídos do Git pelo `.gitignore`. Portanto, cada máquina precisa ter o modelo localmente ou usar um caminho alternativo nos scripts.

## Preparar dados Dolma

Para baixar um novo lote de dados:

```powershell
python download_data.py
```

Os arquivos serão salvos em `dados/dolma/`. O script usa o token definido em `.env` e mantém um manifesto para evitar repetir URLs já utilizadas.

## Treinar com Dolma

```powershell
python treinar_olmo_v2.py
```

O treinamento usa os arquivos disponíveis em `dados/dolma/` e salva o modelo em `modelos/base/olmo_dolma_480m/`. O estado do treinamento é registrado dentro da pasta do modelo.

## Treinar com perguntas do SQuAD

O script baixa o SQuAD v1.1 do Hugging Face e seleciona 500 perguntas com respostas de até três palavras:

```powershell
python treinamento_perguntas.py
```

O script treina três cenários de 20 épocas, variando apenas o learning rate (`1e-5`, `5e-5` e `1e-4`). Eles são treinados separadamente a partir de `modelos/base/olmo_dolma_480m/` e salvos em `modelos/experimentos/learning_rate/20_epocas_lr_1e-5/`, `modelos/experimentos/learning_rate/20_epocas_lr_5e-5/` e `modelos/experimentos/learning_rate/20_epocas_lr_1e-4/`.

As perguntas de treinamento e teste ficam em `dados/squad/`, separadas entre si. Depois de treinar os três cenários, o próprio `treinamento_perguntas.py` carrega cada modelo final e testa as paráfrases, mostrando a resposta gerada e o gabarito.

A avaliação considera correta tanto uma resposta igual ao gabarito quanto uma resposta que contenha o gabarito como expressão completa. Por exemplo, `Paris, France` é considerado correto para o gabarito `Paris`.

Os resultados da comparação entre os modelos são salvos em `resultados/learning_rate/`, nos arquivos CSV, JSON e gráficos. A avaliação também calcula uma curva ROC usando a confiança média do modelo nos tokens da resposta esperada, salva a AUC em `comparacao_acertos_erros.json` e gera `curva_roc.json` e `curva_roc.png`. Os resultados do treinamento ficam no mesmo diretório, junto das métricas da rodada.

Na curva ROC, o rótulo positivo é uma resposta considerada correta pelo critério textual atual, e o escore é a confiança média do modelo na resposta esperada. A AUC mede o quanto esse escore consegue ordenar respostas corretas acima das incorretas; ela não substitui a precisão das respostas geradas.

Para executar somente o teste depois que o modelo estiver treinado:

```powershell
python testar_parafrases.py
```

## Gerar uma resposta

```powershell
python main.py
```

Esse comando usa o modelo em `modelos/base/olmo_dolma_480m/` e executa o prompt definido em `main.py`.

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
python verificador_tokens.py --model ./modelos/base/olmo_dolma_480m --dataset-dir ./dados/dolma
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
