
import os

import cv2
import numpy as np
from ultralytics import YOLO


# ================================================================
# CONFIGURAÇÕES
# ================================================================
ARQUIVO_MODELO = "yolo11n.pt"
ARQUIVO_VIDEO = "walking3.mp4"
ARQUIVO_IMAGEM_FOCO = "foco1.png"

CONFIANCA_MINIMA = 0.25

# Similaridade mínima para aceitar o recorte encontrado.
LIMIAR_SIMILARIDADE = 0.70
# ================================================================

# Carrega a imagem usada como referência inicial.
IMAGEM_FOCO_INICIAL = cv2.imread(
    ARQUIVO_IMAGEM_FOCO,
    cv2.IMREAD_COLOR
)


def similaridade_histogram(imagem_rgb_1, imagem_rgb_2):
    """
    Compara duas imagens RGB por seus histogramas em tons de cinza.

    As imagens podem possuir tamanhos diferentes.

    Parâmetros:
        imagem_rgb_1: primeira imagem RGB no formato NumPy.
        imagem_rgb_2: segunda imagem RGB no formato NumPy.

    Retorno:
        Similaridade entre 0 e 1:
            0 = histogramas totalmente diferentes;
            1 = histogramas idênticos.
    """

    if imagem_rgb_1 is None or imagem_rgb_2 is None:
        raise ValueError("Uma ou ambas as imagens são inválidas.")

    # Verifica se as imagens possuem três canais
    if (
        imagem_rgb_1.ndim != 3
        or imagem_rgb_1.shape[2] != 3
        or imagem_rgb_2.ndim != 3
        or imagem_rgb_2.shape[2] != 3
    ):
        raise ValueError("As imagens devem estar no formato RGB.")

    # Converte as imagens RGB para tons de cinza
    imagem_cinza_1 = cv2.cvtColor(
        imagem_rgb_1,
        cv2.COLOR_RGB2GRAY
    )

    imagem_cinza_2 = cv2.cvtColor(
        imagem_rgb_2,
        cv2.COLOR_RGB2GRAY
    )

    # Calcula os histogramas com 256 níveis de intensidade
    histograma_1 = cv2.calcHist(
        [imagem_cinza_1],  # Imagem
        [0],               # Canal analisado
        None,              # Sem máscara
        [256],             # Quantidade de bins
        [0, 256]           # Intervalo de intensidades
    )

    histograma_2 = cv2.calcHist(
        [imagem_cinza_2],
        [0],
        None,
        [256],
        [0, 256]
    )

    # Normaliza pela soma dos pixels.
    # Isso permite comparar imagens de tamanhos diferentes.
    histograma_1 = cv2.normalize(
        histograma_1,
        None,
        alpha=1.0,
        beta=0.0,
        norm_type=cv2.NORM_L1
    )

    histograma_2 = cv2.normalize(
        histograma_2,
        None,
        alpha=1.0,
        beta=0.0,
        norm_type=cv2.NORM_L1
    )

    # Distância de Bhattacharyya:
    # 0 = histogramas idênticos
    # 1 = histogramas totalmente diferentes
    distancia = cv2.compareHist(
        histograma_1,
        histograma_2,
        cv2.HISTCMP_BHATTACHARYYA
    )

    # Converte distância em similaridade:
    # 0 de distância vira 1 de similaridade;
    # 1 de distância vira 0 de similaridade.
    similaridade = 1.0 - distancia

    # Garante que o resultado permaneça entre 0 e 1
    similaridade = np.clip(
        similaridade,
        0.0,
        1.0
    )

    return float(similaridade)


def objeto_especifico(caixas, imagem_original, imagem_foco):
    """Encontra a caixa com maior similaridade em relação à imagem-foco."""

    altura, largura = imagem_original.shape[:2]

    similaridade_maxima = -1.0
    melhor_imagem_recortada = None
    melhor_caixa = None

    # Percorre todas as caixas detectadas no frame atual.
    for caixa in caixas:
        x1, y1, x2, y2 = caixa

        # Limita as coordenadas às dimensões da imagem.
        x1 = max(0, min(x1, largura - 1))
        y1 = max(0, min(y1, altura - 1))
        x2 = max(0, min(x2, largura))
        y2 = max(0, min(y2, altura))

        if x2 <= x1 or y2 <= y1:
            continue

        imagem_recortada = imagem_original[y1:y2, x1:x2].copy()

        similaridade = similaridade_histogram(
            imagem_recortada,
            imagem_foco
        )

        if similaridade > similaridade_maxima:
            similaridade_maxima = similaridade
            melhor_imagem_recortada = imagem_recortada
            melhor_caixa = (x1, y1, x2, y2)

    # Não aceita o resultado se nenhuma caixa válida foi encontrada
    # ou se a maior similaridade ficou abaixo do limiar.
    if (
        melhor_imagem_recortada is None
        or similaridade_maxima < LIMIAR_SIMILARIDADE
    ):
        return imagem_original, None, None

    # Desenha somente a caixa do recorte mais semelhante.
    imagem_com_caixa = imagem_original.copy()
    x1, y1, x2, y2 = melhor_caixa

    cv2.rectangle(
        imagem_com_caixa,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        10
    )

    cv2.putText(
        imagem_com_caixa,
        f"Similaridade: {similaridade_maxima:.3f}",
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    return imagem_original, imagem_com_caixa, melhor_imagem_recortada


def main():

    # ------------------------------------------------------------
    # 1. Verifica os arquivos de entrada
    # ------------------------------------------------------------
    if not os.path.isfile(ARQUIVO_VIDEO):
        raise FileNotFoundError(
            f"Vídeo não encontrado: {ARQUIVO_VIDEO}"
        )

    if IMAGEM_FOCO_INICIAL is None:
        raise FileNotFoundError(
            f"Imagem-foco não encontrada: {ARQUIVO_IMAGEM_FOCO}"
        )

    # ------------------------------------------------------------
    # 2. Carrega o modelo YOLO já treinado
    # ------------------------------------------------------------
    modelo = YOLO(ARQUIVO_MODELO)

    # ------------------------------------------------------------
    # 3. Abre o vídeo
    # ------------------------------------------------------------
    captura = cv2.VideoCapture(ARQUIVO_VIDEO)

    if not captura.isOpened():
        raise ValueError(
            f"Não foi possível abrir o vídeo: {ARQUIVO_VIDEO}"
        )

    numero_frame = 0
    imagem_foco = IMAGEM_FOCO_INICIAL.copy()

    cv2.namedWindow(
        "Objeto marcado na imagem original",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow("Objeto marcado na imagem original", 640, 360)

    cv2.namedWindow(
        "Objeto recortado",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow("Objeto recortado", 160, 320)

    # ------------------------------------------------------------
    # 4. Percorre os frames do vídeo
    # ------------------------------------------------------------
    while True:

        sucesso, frame = captura.read()

        # Se não conseguiu ler, o vídeo terminou
        if not sucesso:
            break

        numero_frame += 1

        # --------------------------------------------------------
        # 5. Aplica o modelo YOLO ao frame atual
        # --------------------------------------------------------
        resultado = modelo.track(
            source=frame,
            conf=CONFIANCA_MINIMA,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]

        # --------------------------------------------------------
        # 6. Imprime classes e confianças encontradas
        # --------------------------------------------------------
        if resultado.boxes is not None and len(resultado.boxes) > 0:

            classes = (
                resultado.boxes.cls
                .cpu()
                .numpy()
                .astype(int)
            )

            confiancas = (
                resultado.boxes.conf
                .cpu()
                .numpy()
            )

            caixas = (
                resultado.boxes.xyxy
                .cpu()
                .numpy()
                .astype(int)
            )

            # ----------------------------------------------------
            # 7. Procura a caixa mais semelhante à imagem-foco
            # ----------------------------------------------------
            (
                imagem_original,
                imagem_com_caixa,
                imagem_recortada
            ) = objeto_especifico(
                caixas,
                frame,
                imagem_foco
            )

            # ----------------------------------------------------
            # 8. Exibe os dois resultados em janelas separadas
            # ----------------------------------------------------
            if imagem_recortada is not None:
                cv2.imshow(
                    "Objeto recortado",
                    imagem_recortada
                )

                cv2.imshow(
                    "Objeto marcado na imagem original",
                    imagem_com_caixa
                )

        # Pressione ESC para encerrar
        tecla = cv2.waitKey(10)

        if tecla == 27:
            break

         # Pula os próximos N frames
        for _ in range(0):

            sucesso = captura.grab()

            if not sucesso:
                break

            if not sucesso:
                break

    # ------------------------------------------------------------
    # 9. Libera o vídeo e fecha as janelas
    # ------------------------------------------------------------
    captura.release()
    cv2.destroyAllWindows()

    print("\nProcessamento encerrado.")
    print(f"Total de frames processados: {numero_frame}")


if __name__ == "__main__":
    main()
