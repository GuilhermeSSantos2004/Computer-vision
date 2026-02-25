# Este programa deve converter uma imagem colorida para escala de cinza.

from pathlib import Path

import cv2
import matplotlib.pyplot as plt


# ===================== BLOCO DE FUNCOES PARA MANIPULAR A IMAGEM =====
def carregarImagem(path):
    # OpenCV le em BGR por padrao.
    caminho = Path(path)
    if not caminho.is_absolute():
        caminho = Path(__file__).resolve().parent / caminho

    imagem = cv2.imread(str(caminho))
    if imagem is None:
        raise FileNotFoundError(f"Imagem nao encontrada ou formato nao suportado: {caminho}")

    return imagem


def converter(imagem):
    if imagem is None:
        raise ValueError("Imagem nao encontrada")
    return imagem


def converterCinza(imagem):
    # Converte imagem BGR (3 canais) para grayscale (1 canal).
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)


def histograma(imagem):
    plt.hist(imagem.ravel(), bins=256, range=[0, 256])
    plt.title("Histograma de Intensidade")
    plt.xlabel("Intensidade")
    plt.ylabel("Quantidade de pixels")
    plt.show()


def mostrarImagem(imagem, title="Imagem"):
    plt.imshow(imagem, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    img = converter(carregarImagem("imagem.jpg"))
    gray = converterCinza(img)
    mostrarImagem(gray, "Imagem em Escala de Cinza")
    histograma(gray)

# cnn arquitetura 
