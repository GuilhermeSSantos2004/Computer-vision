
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
        "Detec YOLO",
        4
    )

    cv2.resizeWindow("Detec YOLO", 320, 180)

    cv2.namedWindow(
        "Objeto selecionado",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow("Objeto selecionado", 320, 320)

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
            # Exibe somente o objeto escolhido em outra janela
            # ----------------------------------------------------
            indice_objeto = NUMERO_OBJETO_EXIBIR - 1

            x1, y1, x2, y2 = caixas[indice_objeto]
            objeto_recortado = frame[y1:y2, x1:x2]
            cv2.imshow("Objeto selecionado",objeto_recortado)

        # --------------------------------------------------------
        # 7. Desenha caixas, classes e confianças
        # --------------------------------------------------------
        frame_resultado = resultado.plot(
            conf=True,
            labels=True,
            line_width=2
        )

        # --------------------------------------------------------
        # 8. Exibe o frame processado
        # --------------------------------------------------------
        cv2.imshow(
            "Detec YOLO",
            frame_resultado
        )

        # Pressione ESC para encerrar
        tecla = cv2.waitKey(60)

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
