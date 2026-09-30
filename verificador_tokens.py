import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def resolver_modelo(modelo: str | None) -> str:
    modelo_padrao = "./olmo_dolma_480m"

    if modelo:
        candidato = modelo
        if Path(candidato).exists():
            return str(Path(candidato))
        return candidato

    caminho_padrao = Path(modelo_padrao)
    if caminho_padrao.exists():
        return str(caminho_padrao)

    return modelo_padrao


def listar_arquivos(diretorio: Path, padrao: str) -> list[Path]:
    if diretorio.is_file():
        return [diretorio]

    return sorted(diretorio.glob(padrao))


def contar_tokens_em_arquivo(tokenizer, caminho: Path) -> tuple[int, int, int]:
    total_tokens = 0
    linhas_processadas = 0
    linhas_vazias = 0

    with caminho.open("r", encoding="utf-8") as arquivo:
        for linha in arquivo:
            texto = linha.rstrip("\r\n")
            if not texto.strip():
                linhas_vazias += 1
                continue

            total_tokens += len(tokenizer.encode(texto, add_special_tokens=False))
            linhas_processadas += 1

    return total_tokens, linhas_processadas, linhas_vazias


def ler_tokens_registrados(modelo: Path) -> int | None:
    caminho_estado = modelo / "treinamento_estado.json"
    if not caminho_estado.exists():
        return None

    with caminho_estado.open("r", encoding="utf-8") as arquivo:
        estado = json.load(arquivo)

    return estado.get("trained_tokens")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Conta tokens em arquivos de texto usando o tokenizer do modelo do projeto."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dolma_tokens"),
        help="Diretório contendo os arquivos .txt do dataset.",
    )
    parser.add_argument(
        "--pattern",
        default="*.txt",
        help="Padrão de arquivos a processar. Ex.: 'dolma_*.txt'.",
    )
    parser.add_argument(
        "--model",
        default="./olmo_dolma_480m",
        help="Diretório do modelo local a usar no tokenizer. O padrão do módulo é ./olmo_dolma_480m.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Limita a quantidade de arquivos processados.",
    )
    args = parser.parse_args()

    modelo_resolvido = resolver_modelo(args.model)
    print(f"Carregando tokenizer do modelo: {modelo_resolvido}")
    tokenizer = AutoTokenizer.from_pretrained(modelo_resolvido, trust_remote_code=True)

    caminho_modelo = Path(modelo_resolvido)
    print(f"Vocabulário do tokenizer: {len(tokenizer):,} tokens")

    tokens_registrados = ler_tokens_registrados(caminho_modelo)
    if tokens_registrados is not None:
        print(f"Tokens registrados no treinamento: {tokens_registrados:,}")

    arquivos = listar_arquivos(args.dataset_dir, args.pattern)
    if args.max_files is not None:
        arquivos = arquivos[: args.max_files]

    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum arquivo encontrado em '{args.dataset_dir}' com o padrão '{args.pattern}'."
        )

    total_geral = 0

    print(f"Arquivos encontrados: {len(arquivos)}")
    for caminho in arquivos:
        total_tokens, linhas, vazias = contar_tokens_em_arquivo(tokenizer, caminho)
        total_geral += total_tokens
        print(
            f"{caminho.name}: {total_tokens:,} tokens | "
            f"linhas processadas: {linhas:,} | linhas vazias: {vazias:,}"
        )

    print(f"\nTotal geral: {total_geral:,} tokens")


if __name__ == "__main__":
    main()