"""
Exemplo simples: carrega um YOLO pre-treinado, detecta objetos em uma
imagem, imprime classe/confianca e exibe o resultado com OpenCV.

Instalacao:
    pip install ultralytics opencv-python
"""

import os

import cv2
from ultralytics import YOLO


# ================================================================
# CONFIGURACOES (altere apenas esta parte, se desejar)
# ================================================================
ARQUIVO_MODELO = "yolo11n.pt"       # Modelo pequeno, pre-treinado no COCO
ARQUIVO_IMAGEM = "gato5.jpg"       # Imagem que sera analisada
CONFIANCA_MINIMA = 0.25              # Ignora deteccoes abaixo de 25%
ARQUIVO_RESULTADO = "resultado_yolo.jpg"
# ================================================================


def main():

    # 1. Verifica e le a imagem com o OpenCV.
    if not os.path.isfile(ARQUIVO_IMAGEM):
        raise FileNotFoundError(
            f"Imagem nao encontrada: {ARQUIVO_IMAGEM}\n"
            "Coloque a imagem na mesma pasta do programa ou informe o caminho completo."
        )

    imagem = cv2.imread(ARQUIVO_IMAGEM)
    if imagem is None:
        raise ValueError(f"O OpenCV nao conseguiu ler a imagem: {ARQUIVO_IMAGEM}")

    # 2. Carrega a arquitetura e os pesos ja treinados.
    # Na primeira execucao, o arquivo .pt e baixado automaticamente.
    modelo = YOLO(ARQUIVO_MODELO)

    # 3. Aplica o YOLO a imagem.
    resultado = modelo.predict(
        source=imagem,
        conf=CONFIANCA_MINIMA,
        verbose=False,
    )[0]

    # plota o resultado
    imagem_resultado = resultado.plot(
        conf=True,
        labels=True,
        line_width=2,
    )

    cv2.namedWindow("Resultado YOLO", cv2.WINDOW_NORMAL)
    cv2.imshow("Resultado YOLO", imagem_resultado)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
