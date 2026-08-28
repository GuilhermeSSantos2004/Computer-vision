
import os

import cv2
from ultralytics import YOLO


# ================================================================
# CONFIGURAÇÕES
# ================================================================
ARQUIVO_MODELO = "yolo11n.pt"
ARQUIVO_VIDEO = "walking3.mp4"

CONFIANCA_MINIMA = 0.25

# Número do objeto que será mostrado separadamente.
# A numeração segue a ordem das detecções do YOLO em cada frame: 1, 2, 3...
NUMERO_OBJETO_EXIBIR = 4
# ================================================================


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


def objeto_especifico(classes, caixas, imagem_original):
    """Recorta um objeto e marca somente sua caixa na imagem original."""

    # A lista começa no índice 0; por isso, subtraímos 1.
    indice_objeto = NUMERO_OBJETO_EXIBIR - 1

    # Verifica se o objeto escolhido existe no frame atual.
    if indice_objeto < 0 or indice_objeto >= len(caixas):
        return None, None

    id_classe = classes[indice_objeto]
    x1, y1, x2, y2 = caixas[indice_objeto]

    # Limita as coordenadas às dimensões da imagem.
    altura, largura = imagem_original.shape[:2]
    x1 = max(0, min(x1, largura - 1))
    y1 = max(0, min(y1, altura - 1))
    x2 = max(0, min(x2, largura))
    y2 = max(0, min(y2, altura))

    if x2 <= x1 or y2 <= y1:
        return None, None

    # Retorna uma cópia independente do recorte.
    imagem_recortada = imagem_original[y1:y2, x1:x2].copy()

    # Copia a imagem original e desenha somente a caixa escolhida.
    imagem_com_caixa = imagem_original.copy()

    cv2.rectangle(
        imagem_com_caixa,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        10
    )

    cv2.putText(
        imagem_com_caixa,
        f"Objeto {NUMERO_OBJETO_EXIBIR} - classe {id_classe}",
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    return imagem_recortada, imagem_com_caixa


def main():

    # ------------------------------------------------------------
    # 1. Verifica o arquivo de vídeo
    # ------------------------------------------------------------
    if not os.path.isfile(ARQUIVO_VIDEO):
        raise FileNotFoundError(
            f"Vídeo não encontrado: {ARQUIVO_VIDEO}"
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
            # 7. Obtém o recorte e a imagem com uma única caixa
            # ----------------------------------------------------
            imagem_recortada, imagem_com_caixa = objeto_especifico(
                classes,
                caixas,
                frame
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
