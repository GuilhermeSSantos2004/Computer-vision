
import os

import cv2
from ultralytics import YOLO

from Similaridades import similaridade_hsv162 as caulcular_similaridade
#from Similaridades import similaridade_ssim as caulcular_similaridade
#from Similaridades import similaridade_orientacoes as caulcular_similaridade
#from Similaridades import similaridade_hsv_orientacao as caulcular_similaridade

# ================================================================
# CONFIGURAÇÕES
# ================================================================
ARQUIVO_MODELO = "yolo11n.pt"
ARQUIVO_VIDEO = "walking3.mp4"
ARQUIVO_IMAGEM_FOCO = "foco3.png"

CONFIANCA_MINIMA = 0.25

# Similaridade mínima para aceitar o recorte encontrado.
LIMIAR_SIMILARIDADE = 0.20

# ================================================================

# Carrega a imagem usada como referência inicial.
IMAGEM_FOCO_INICIAL = cv2.imread(
    ARQUIVO_IMAGEM_FOCO,
    cv2.IMREAD_COLOR
)


def objeto_especifico(caixas, imagem_original, imagem_foco):
    """Encontra a caixa com maior similaridade em relação à imagem-foco."""

    altura, largura = imagem_original.shape[:2]

    similaridade_maxima = -1.0
    melhor_imagem_recortada = None
    melhor_caixa = None

    # Percorre todas as caixas detectadas no frame atual.
    for numero_caixa, caixa in enumerate(caixas, start=1):
        x1, y1, x2, y2 = caixa

        # Limita as coordenadas às dimensões da imagem.
        x1 = max(0, min(x1, largura - 1))
        y1 = max(0, min(y1, altura - 1))
        x2 = max(0, min(x2, largura))
        y2 = max(0, min(y2, altura))

        if x2 <= x1 or y2 <= y1:
            continue

        imagem_recortada = imagem_original[y1:y2, x1:x2].copy()

        similaridade = caulcular_similaridade(
            imagem_recortada,
            imagem_foco
        )

        print(
            f"  Pessoa {numero_caixa}/{len(caixas)}: "
            f"SSIM = {similaridade:.4f}"
        )

        if similaridade > similaridade_maxima:
            similaridade_maxima = similaridade
            melhor_imagem_recortada = imagem_recortada
            melhor_caixa = (x1, y1, x2, y2)

    if melhor_imagem_recortada is not None:
        print(
            "  Maior similaridade do frame: "
            f"{similaridade_maxima:.4f}"
        )
    else:
        print("  Nenhuma caixa de pessoa válida neste frame.")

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
        print(f"Frame {numero_frame}: iniciando YOLO")

        resultado = modelo.track(
            source=frame,
            conf=CONFIANCA_MINIMA,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]

        numero_objetos = (
            len(resultado.boxes)
            if resultado.boxes is not None
            else 0
        )

        print(
            f"Frame {numero_frame}: "
            f"{numero_objetos} objetos encontrados"
        )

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

            # No conjunto COCO usado pelo YOLO, a classe 0 é "person".
            mascara_pessoas = classes == 0
            caixas_pessoas = caixas[mascara_pessoas]

            print(
                f"Frame {numero_frame}: "
                f"{len(caixas_pessoas)} pessoas serão comparadas"
            )

            # ----------------------------------------------------
            # 7. Procura a caixa mais semelhante à imagem-foco
            # ----------------------------------------------------
            (
                imagem_original,
                imagem_com_caixa,
                imagem_recortada
            ) = objeto_especifico(
                caixas_pessoas,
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

            else:
                # Atualiza a janela mesmo quando nenhuma pessoa
                # alcança o limiar mínimo de similaridade.
                cv2.imshow(
                    "Objeto marcado na imagem original",
                    frame
                )

        else:
            # Atualiza a janela também quando o YOLO não encontra objetos.
            cv2.imshow(
                "Objeto marcado na imagem original",
                frame
            )

        # Pressione ESC para encerrar
        tecla = cv2.waitKey(1)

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
