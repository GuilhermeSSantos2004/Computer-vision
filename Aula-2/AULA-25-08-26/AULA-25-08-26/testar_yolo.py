"""Testa uma YOLO11 pre-treinada em uma imagem.

Instalacao:
    pip install ultralytics opencv-python

Uso simples:
    python testar_yolo.py imagem.jpg

Uso com opcoes:
    python testar_yolo.py imagem.jpg --saida resultado.jpg --confianca 0.25
"""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def criar_argumentos():
    parser = ArgumentParser(description="Detecta objetos em uma imagem com YOLO11.")
    parser.add_argument("imagem", help="Caminho da imagem de entrada (JPG, PNG etc.).")
    parser.add_argument(
        "--saida",
        default="resultado_yolo.jpg",
        help="Caminho da imagem de resultado (padrao: resultado_yolo.jpg).",
    )

    parser.add_argument(
        "--modelo",
        default="yolo11n.pt",
        help="Modelo YOLO a utilizar (padrao: yolo11n.pt).",
    )

    parser.add_argument(
        "--confianca",
        type=float,
        default=0.25,
        help="Confianca minima, entre 0 e 1 (padrao: 0.25).",
    )
    
    parser.add_argument(
        "--nao-mostrar",
        action="store_true",
        help="Nao abre a janela com a imagem resultante.",
    )
    return parser.parse_args()


def main():

    args = criar_argumentos()
    caminho_imagem = Path(args.imagem)
    caminho_saida = Path(args.saida)

    if not caminho_imagem.is_file():
        raise FileNotFoundError(f"Imagem nao encontrada: {caminho_imagem}")

    if not 0.0 <= args.confianca <= 1.0:
        raise ValueError("A confianca deve estar entre 0 e 1.")

    imagem = cv2.imread(str(caminho_imagem))

    if imagem is None:
        raise ValueError(f"Nao foi possivel ler a imagem: {caminho_imagem}")

    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    nome_dispositivo = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print(f"Carregando o modelo: {args.modelo}")
    print(f"Dispositivo utilizado: {nome_dispositivo}")
    
    modelo = YOLO(args.modelo)

    resultados = modelo.predict(
        source=imagem,
        conf=args.confianca,
        device=dispositivo,
        verbose=False,
    )

    resultado = resultados[0]
    imagem_anotada = resultado.plot()

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(caminho_saida), imagem_anotada):
        raise OSError(f"Nao foi possivel salvar: {caminho_saida}")

    quantidade = 0 if resultado.boxes is None else len(resultado.boxes)
    print(f"\nObjetos detectados: {quantidade}")

    if resultado.boxes is not None:
        for numero, caixa in enumerate(resultado.boxes, start=1):
            classe_id = int(caixa.cls.item())
            confianca = float(caixa.conf.item())
            x1, y1, x2, y2 = caixa.xyxy[0].cpu().tolist()
            nome_classe = modelo.names[classe_id]

            print(
                f"{numero:02d}. Classe: {nome_classe:<15} "
                f"Confianca: {confianca:.2%}  "
                f"Caixa: ({x1:.1f}, {y1:.1f}) - ({x2:.1f}, {y2:.1f})"
            )

    print(f"\nResultado salvo em: {caminho_saida.resolve()}")

    if not args.nao_mostrar:
        cv2.namedWindow("Deteccoes da YOLO",4)
        cv2.imshow("Deteccoes da YOLO", imagem_anotada)
        print("Pressione qualquer tecla na janela da imagem para fechar.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
