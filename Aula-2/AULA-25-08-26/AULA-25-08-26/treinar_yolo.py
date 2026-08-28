import os
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


# ================================================================
# CONFIGURAÇÕES
# ================================================================

# Modelo YOLO já pré-treinado que será usado como ponto de partida.
MODELO_INICIAL = "yolo11n.pt"

# Arquivo que descreve as imagens, anotações e classes do dataset.
ARQUIVO_DATASET = "dataset.yaml"

# Nome do arquivo final que será carregado pelo código de teste.
ARQUIVO_MODELO_FINAL = "modelo_treinado.pt"

NUMERO_EPOCAS = 100
TAMANHO_IMAGEM = 640
TAMANHO_LOTE = 8
PACIENCIA = 20
NUMERO_WORKERS = 4
SEMENTE_ALEATORIA = 42

# Pasta na qual o Ultralytics armazenará todos os resultados.
PASTA_PROJETO = "resultados_treinamento"
NOME_TREINAMENTO = "yolo11n_personalizado"

# Usa a GPU 0 quando CUDA estiver disponível; caso contrário, usa CPU.
DISPOSITIVO = 0 if torch.cuda.is_available() else "cpu"

# ================================================================


def main():

    # ------------------------------------------------------------
    # 1. Verifica o arquivo de configuração do dataset
    # ------------------------------------------------------------
    if not os.path.isfile(ARQUIVO_DATASET):
        raise FileNotFoundError(
            f"Dataset não encontrado: {ARQUIVO_DATASET}"
        )

    print("Dispositivo utilizado:", DISPOSITIVO)
    print("Modelo inicial:", MODELO_INICIAL)
    print("Dataset:", ARQUIVO_DATASET)

    # ------------------------------------------------------------
    # 2. Carrega o YOLO pré-treinado
    # ------------------------------------------------------------
    modelo = YOLO(MODELO_INICIAL)

    # ------------------------------------------------------------
    # 3. Treina o modelo com o dataset personalizado
    # ------------------------------------------------------------
    resultados = modelo.train(
        data=ARQUIVO_DATASET,
        epochs=NUMERO_EPOCAS,
        imgsz=TAMANHO_IMAGEM,
        batch=TAMANHO_LOTE,
        device=DISPOSITIVO,
        workers=NUMERO_WORKERS,
        patience=PACIENCIA,
        seed=SEMENTE_ALEATORIA,
        project=PASTA_PROJETO,
        name=NOME_TREINAMENTO,
        pretrained=True,
        optimizer="auto",
        amp=True,
        cache=False,
        plots=True,
        verbose=True
    )

    # ------------------------------------------------------------
    # 4. Localiza o melhor modelo produzido pelo treinamento
    # ------------------------------------------------------------
    pasta_resultados = Path(resultados.save_dir)

    melhor_modelo = (
        pasta_resultados
        / "weights"
        / "best.pt"
    )

    if not melhor_modelo.is_file():
        raise FileNotFoundError(
            f"O modelo best.pt não foi encontrado em: {melhor_modelo}"
        )

    # ------------------------------------------------------------
    # 5. Copia o melhor modelo para a pasta atual
    # ------------------------------------------------------------
    shutil.copy2(
        melhor_modelo,
        ARQUIVO_MODELO_FINAL
    )

    print("\nTreinamento concluído.")
    print("Melhor modelo original:", melhor_modelo)
    print("Modelo copiado para:", ARQUIVO_MODELO_FINAL)
    print(
        "\nNo código de teste, use:\n"
        f'ARQUIVO_MODELO = "{ARQUIVO_MODELO_FINAL}"'
    )


if __name__ == "__main__":
    main()
