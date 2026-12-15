"""Compara VNE x PSIR real nos trios de teste (métricas de imagem, por corte).

A comparação clínica (realce presente/ausente por segmento, carga de realce por
FWHM/nSD, ICC e Bland-Altman) é feita depois com os DICOM do VNE no CineDeck e
no cardiometry-estudo, com os mesmos contornos nos dois.
"""
from __future__ import annotations

import csv
import os

import numpy as np
from scipy import ndimage

from . import normalizar
from .onnx_io import ModeloONNX
from .treino import carregar_npz, ler_manifesto


def ssim(a, b, m, sigma=1.5, L=1.0):
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    f = lambda x: ndimage.gaussian_filter(x, sigma)
    ma, mb = f(a), f(b)
    va, vb, cov = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return float(s[m > 0].mean())


def avaliar(dados: str, modelo: str, saida: str, divisao="teste", log=print) -> str:
    from .inferir import painel
    os.makedirs(saida, exist_ok=True)
    m = ModeloONNX(modelo)
    linhas = ler_manifesto(dados, divisao)
    res = []
    for l in linhas:
        t = carregar_npz(os.path.join(dados, l["arquivo"]))
        cine, ir, t1 = normalizar.entradas(t)
        y = normalizar.alvo(t)[0]
        msk = t["mascara"]
        v = m(cine, ir, t1)
        dif = (v - y)[msk > 0]
        mse = float(np.mean(dif ** 2))
        res.append({"arquivo": l["arquivo"], "paciente": l["paciente"],
                    "mae": float(np.mean(np.abs(dif))), "psnr": float(10 * np.log10(1.0 / max(mse, 1e-12))),
                    "ssim": ssim(np.clip(v, -0.2, 1.5), np.clip(y, -0.2, 1.5), msk)})
        painel(t, v * msk, os.path.join(saida, l["arquivo"].replace(".npz", ".png")))
    arq = os.path.join(saida, f"metricas_{divisao}.csv")
    if res:
        with open(arq, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
            w.writeheader(); w.writerows(res)
        for k in ("mae", "psnr", "ssim"):
            v = np.array([r[k] for r in res])
            log(f"{k}: média {v.mean():.3f}  DP {v.std():.3f}  (n={len(v)} cortes)")
    else:
        log(f"nenhum trio na divisão '{divisao}'")
    return arq
