"""Linha de comando: vne-incor parear | treinar | exportar | avaliar | inferir | anonimizar."""
from __future__ import annotations

import argparse
import glob
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vne-incor", description="Realce tardio virtual (pesquisa)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("anonimizar", help="copia exames anonimizados (só séries do VNE)")
    p.add_argument("entrada", help="pasta de um exame")
    p.add_argument("saida")
    p.add_argument("--codigo", required=True, help="código do caso, ex. VNE0001 (guarde a tabela de-para no hospital)")
    p.add_argument("--segredo", required=True, help="frase secreta para trocar os UIDs (a mesma em todos os exames)")
    p.add_argument("--todas-series", action="store_true")

    p = sub.add_parser("parear", help="monta os trios cine + IR + T1 + PSIR (.npz) e o manifesto")
    p.add_argument("exames", nargs="+", help="pastas de exames (aceita curinga)")
    p.add_argument("--saida", required=True)

    p = sub.add_parser("treinar", help="treina o gerador (GAN condicional)")
    p.add_argument("dados", help="pasta com manifesto.csv e .npz")
    p.add_argument("--saida", required=True)
    p.add_argument("--epocas", type=int, default=200)
    p.add_argument("--lote", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--peso-l1", type=float, default=50.0)
    p.add_argument("--peso-adv", type=float, default=1.0)
    p.add_argument("--peso-vgg", type=float, default=0.0, help="ex. 5 (precisa de torchvision e baixar VGG16)")
    p.add_argument("--base", type=int, default=12, help="largura da U-Net")
    p.add_argument("--repetir", type=int, default=4, help="repetições do conjunto por época (com aumento)")
    p.add_argument("--dispositivo", default="auto")

    p = sub.add_parser("exportar", help="exporta o gerador para ONNX (CineDeck)")
    p.add_argument("checkpoint")
    p.add_argument("--saida", required=True)

    p = sub.add_parser("avaliar", help="VNE x PSIR nos trios de teste")
    p.add_argument("dados")
    p.add_argument("--modelo", required=True, help=".onnx")
    p.add_argument("--saida", required=True)
    p.add_argument("--divisao", default="teste")

    p = sub.add_parser("inferir", help="gera a série DICOM do VNE para um exame")
    p.add_argument("exame")
    p.add_argument("--modelo", required=True, help=".onnx")
    p.add_argument("--saida", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "anonimizar":
        from .anonimizar import anonimizar_pasta, filtro_vne
        anonimizar_pasta(a.entrada, a.saida, a.codigo, a.segredo, None if a.todas_series else filtro_vne)
    elif a.cmd == "parear":
        from .parear import parear_lote
        pastas = sorted({q for e in a.exames for q in (glob.glob(e) or [e]) if os.path.isdir(q)})
        parear_lote(pastas, a.saida)
    elif a.cmd == "treinar":
        from .treino import treinar
        treinar(a.dados, a.saida, a.epocas, a.lote, a.lr, a.peso_l1, a.peso_adv, a.peso_vgg,
                a.base, a.dispositivo, a.repetir)
    elif a.cmd == "exportar":
        from .onnx_io import exportar
        print(exportar(a.checkpoint, a.saida))
    elif a.cmd == "avaliar":
        from .avaliar import avaliar
        avaliar(a.dados, a.modelo, a.saida, a.divisao)
    elif a.cmd == "inferir":
        from .inferir import inferir_exame
        inferir_exame(a.exame, a.modelo, a.saida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
