# Estabilidade LLM

Projeto de experimentação com modelos de linguagem OLMo, dados Dolma e perguntas factuais do SQuAD. O repositório inclui scripts para preparar dados, treinar o modelo, gerar respostas e contar tokens.

O histórico, o objetivo e os resultados exploratórios estão no [relatório de andamento](output/docx/relatorio_estabilidade_llms_dezembro_2026.docx).

## Estrutura principal

- `dados/dolma/`: arquivos de texto e manifesto do Dolma.
- `dados/squad/`: questões e paráfrases da base revisada do projeto.
- `modelos/base/`: modelos base e checkpoints do pré-treinamento.
- `modelos/experimentos/`: modelos gerados pelos experimentos ativos.
- `arquivo/experimentos_antigos/`: modelos de experimentos anteriores, preservados sem participar dos testes atuais.
- `resultados/`: saídas das próximas execuções.
- `arquivo/resultados_antigos/`: saídas de pilotos e experimentos anteriores.
- `arquivo/revisao_base/`: cópia da fonte do SQuAD e materiais usados na revisão.

| Fluxo | Script | O que faz |
| --- | --- | --- |
| Avaliação | `executar_inferencia.py` | Executa o modelo treinado e calcula os acertos nas paráfrases e nas perguntas originais. |
| Ajuste fino | `treinamento_perguntas.py` | Treina o OLMo com perguntas do SQuAD e salva os modelos gerados. |
| Pré-treino | `download_data.py` | Baixa lotes de texto do Dolma. |
| Pré-treino | `contar_tokens_dolma.py` | Conta os tokens dos lotes e consulta o estado do modelo. |
| Pré-treino | `treinar_olmo_v2.py` | Continua o pré-treino do OLMo com um lote do Dolma. |

## Requisitos

- Python 3.10 ou superior
- PyTorch
- Transformers
- Datasets
- Accelerate
- Hugging Face Hub
- python-dotenv
- GPU NVIDIA recomendada para treinamento

Instale as dependências principais:

```powershell
pip install torch transformers datasets accelerate huggingface_hub python-dotenv numpy
```

## Token do Hugging Face

`download_data.py` exige um token do Hugging Face. Crie um arquivo `.env` na raiz do projeto:

```env
HF_TOKEN=seu_token_do_huggingface
```

Não publique esse arquivo. Ele já está incluído no `.gitignore`.

## Modelo local

O modelo padrão de inferência é o OLMo local ajustado com SQuAD, salvo em `modelos/experimentos/learning_rate/20_epocas_lr_1e-4/`. Esse checkpoint deriva do OLMo pré-treinado localmente com Dolma. Os pesos ficam fora do Git por causa do tamanho.

O OLMo de 480 milhões de tokens permanece em `modelos/base/olmo_dolma_480m/` como referência histórica e ponto de partida para rodadas de treino iniciadas explicitamente. O checkpoint inicial de 80 milhões de tokens fica em `arquivo/experimentos_antigos/olmo_dolma_80m/`.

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

O script lê as 500 perguntas originais de `dados/squad/questoes_projeto.json` e faz um ajuste fino independente para cada taxa de aprendizado. A inferência usa as mesmas perguntas e suas paráfrases, então o resultado mede o desempenho sobre fatos vistos no treino.

```powershell
python treinamento_perguntas.py
```

Edite `TAXAS_APRENDIZADO` no topo do arquivo para escolher as taxas. A configuração atual usa `5e-5` e `1e-4`, com 20 épocas por taxa. Cada treino começa no OLMo base e salva seu modelo em uma subpasta `lr_...` dentro da nova rodada em `modelos/experimentos/testeFinal/`.

## Testar o modelo treinado

`executar_inferencia.py` carrega o checkpoint indicado em `MODELO` e responde às perguntas selecionadas pelo `LIMITE_QUESTOES` e às cinco paráfrases de cada uma. O prompt pede uma resposta factual curta e inclui dois exemplos fixos. A geração usa até 16 novos tokens e para ao encontrar uma quebra de linha ou um novo marcador `Question:` ou `Answer:`. Para testar toda a base, use `LIMITE_QUESTOES = 500`.

```powershell
python executar_inferencia.py
```

O terminal mostra o total de acertos nas paráfrases e nas originais. O JSON em `resultados/` registra a resposta bruta, a resposta normalizada e o campo `acertou`. A correção compara a resposta curta inteira com o gabarito. Ela aceita números isolados de zero a dezenove por extenso em inglês, como `eight` e `8`, e trata separadores de milhar sem descartar decimais, sinais ou unidades. Coincidências parciais recebem `revisar: true` e ficam disponíveis para inspeção. O gabarito de cada questão é usado na correção.

Para rodar uma amostra, edite `LIMITE_QUESTOES` no topo do script. Para testar outro checkpoint, edite `MODELO`. O script grava o resultado ao terminar a rodada.

### Base de perguntas

A base foi adaptada do SQuAD 1.1 e usa dois arquivos em `dados/squad/`. [SQuAD 1.1 de Rajpurkar et al.](https://rajpurkar.github.io/SQuAD-explorer/) · [Licença CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

- `questoes_projeto.json` contém 500 perguntas originais, cada uma com `id`, `question` e `answer`.
- `parafrases_projeto.json` contém 2.500 paráfrases com os mesmos campos. Cada grupo de cinco usa o `id` e o gabarito da pergunta original. A ordem no arquivo define a ordem das cinco variantes.

O relatório de andamento registra os resultados anteriores de AUROC e perplexidade.

## Contar tokens

Para contar os tokens de todos os arquivos `.txt` do Dolma:

```powershell
python contar_tokens_dolma.py
```

Para verificar apenas um arquivo:

```powershell
python contar_tokens_dolma.py --max-files 1
```

Também é possível indicar outro modelo ou diretório de dados:

```powershell
python contar_tokens_dolma.py --model ./modelos/base/olmo_dolma_480m --dataset-dir ./dados/dolma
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
