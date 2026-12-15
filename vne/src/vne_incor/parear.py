"""Pareamento corte a corte: mapa T1 nativo + imagens IR do MOLLI + cine + PSIR.

Segue o critério de Zhang 2021: planos com |cos| > 0,9 e distância entre cortes
< 4 mm. Tudo é reamostrado numa grade comum de TAM x TAM pixels de PIXEL_MM,
no plano do mapa T1, centrada no coração (centro achado pelo desvio-padrão
temporal do cine, que só é alto onde há movimento cardíaco).

Cada trio vira um .npz sem identificação do paciente:
  cine (N_FASES,H,W) float32, ir (N_IR,H,W), ti (N_IR,), t1 (H,W) em ms,
  lge (H,W) PSIR cru (ou ausente na inferência), grade (origem, linha, coluna, mm)
e uma linha no manifesto.csv com um código do paciente (hash), não o ID.
"""
from __future__ import annotations

import csv
import hashlib
import os
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import N_FASES, N_IR, PIXEL_MM, TAM
from .dicom_io import Imagem, Serie, agrupar_por_corte, classificar, e_pre_contraste, ler_pasta

COS_MIN = 0.9
DIST_MAX_MM = 4.0


@dataclass
class Grade:
    origem: np.ndarray   # posição (mm) do pixel [0,0]
    linha: np.ndarray    # direção de j (colunas crescentes)
    coluna: np.ndarray   # direção de i (linhas crescentes)
    mm: float
    tam: int

    def pontos(self) -> np.ndarray:
        i, j = np.mgrid[0:self.tam, 0:self.tam].astype(np.float64)
        return (self.origem[None, None, :]
                + j[..., None] * self.mm * self.linha
                + i[..., None] * self.mm * self.coluna)

    def como_dict(self):
        return {"origem": self.origem, "linha": self.linha, "coluna": self.coluna,
                "mm": np.float64(self.mm), "tam": np.int64(self.tam)}


def _indices(im: Imagem, pts: np.ndarray):
    d = pts - im.ipp
    return (d @ im.coluna) / im.espac[0], (d @ im.linha) / im.espac[1]


def amostrar(im: Imagem, pix: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Interpola `pix` (da imagem `im`) nos pontos 3D `pts`, projetando-os no plano dela."""
    i, j = _indices(im, pts)
    return ndimage.map_coordinates(pix, [i, j], order=1, mode="constant", cval=0.0).astype(np.float32)


def dentro(im: Imagem, pts: np.ndarray) -> np.ndarray:
    """1 onde o ponto cai dentro do FOV da imagem."""
    i, j = _indices(im, pts)
    return ((i >= 0) & (i <= im.linhas - 1) & (j >= 0) & (j <= im.colunas - 1)).astype(np.uint8)


def distancia_planos(a: Imagem, b: Imagem) -> tuple[float, float]:
    cos = abs(float(np.dot(a.normal, b.normal)))
    dist = abs(float(np.dot(a.normal, b.centro - a.centro)))
    return cos, dist


def _melhor(ref: Imagem, grupos, penal=lambda g: 0.0):
    melhor, nota = None, None
    for g in grupos:
        cos, dist = distancia_planos(ref, g[0])
        if cos <= COS_MIN or dist >= DIST_MAX_MM:
            continue
        n = dist + penal(g)
        if nota is None or n < nota:
            melhor, nota = g, n
    return melhor


def centro_cardiaco(cine: list[Imagem]) -> np.ndarray:
    """Ponto 3D no meio do coração: centroide da região de maior desvio-padrão
    temporal do cine (só o coração se mexe numa apneia)."""
    pilha = np.stack([im.pixels() for im in cine])
    dp = pilha.std(0)
    h, w = dp.shape
    m = np.zeros_like(dp)
    m[int(h * .2):int(h * .8), int(w * .2):int(w * .8)] = 1  # ignora bordas do FOV
    dp = ndimage.gaussian_filter(dp, 10.0 / cine[0].espac[0]) * m
    peso = np.clip(dp - 0.5 * dp.max(), 0, None)
    # fica só com a mancha conexa que contém o máximo (evita somar estruturas longe)
    rot, _ = ndimage.label(peso > 0)
    peso = peso * (rot == rot[np.unravel_index(np.argmax(peso), peso.shape)])
    ii, jj = np.mgrid[0:h, 0:w]
    i, j = (peso * ii).sum() / peso.sum(), (peso * jj).sum() / peso.sum()
    im = cine[0]
    return im.ipp + j * im.espac[1] * im.linha + i * im.espac[0] * im.coluna


def grade_no_plano(t1: Imagem, centro3d: np.ndarray, tam=TAM, mm=PIXEL_MM) -> Grade:
    # projeta o centro no plano do T1
    c = centro3d - np.dot(centro3d - t1.ipp, t1.normal) * t1.normal
    meio = (tam - 1) / 2 * mm
    origem = c - meio * t1.linha - meio * t1.coluna
    return Grade(origem, t1.linha.copy(), t1.coluna.copy(), mm, tam)


def _fases_fixas(pilha: np.ndarray, n=N_FASES) -> np.ndarray:
    """Reamostra o ciclo (T,H,W) para n fases por interpolação linear circular."""
    t = pilha.shape[0]
    if t == n:
        return pilha
    x = np.arange(n) * t / n
    i0 = np.floor(x).astype(int) % t
    i1 = (i0 + 1) % t
    f = (x - np.floor(x))[:, None, None]
    return ((1 - f) * pilha[i0] + f * pilha[i1]).astype(np.float32)


def _ir_fixas(pilha: np.ndarray, tis: np.ndarray, n=N_IR):
    o = np.argsort(tis)
    pilha, tis = pilha[o], tis[o]
    if len(tis) == n:
        return pilha, tis
    idx = np.round(np.linspace(0, len(tis) - 1, n)).astype(int)
    return pilha[idx], tis[idx]


def codigo_paciente(pid: str, estudo: str) -> str:
    return hashlib.sha256((pid or estudo).encode()).hexdigest()[:12]


def parear_exame(pasta: str, exigir_lge: bool = True, log=print) -> list[dict]:
    """Devolve a lista de trios (dicts com arrays) de um exame."""
    series = ler_pasta(pasta)
    cl = classificar(series)
    psir = cl["psir"]
    mapas = [s for s in cl["t1map"] if e_pre_contraste(s, psir)]
    irs = [s for s in cl["ir"] if e_pre_contraste(s, psir)]
    cortes_cine = [g for s in cl["cine"] for g in agrupar_por_corte(s.imagens) if len(g) >= 10]
    cortes_psir = []
    for s in psir:
        for g in agrupar_por_corte(s.imagens):
            cortes_psir.append(g)
    cortes_ir = [g for s in irs for g in agrupar_por_corte(s.imagens)
                 if len({i.ti for i in g}) >= 5]

    trios = []
    for s in mapas:
        for t1 in s.imagens:
            nome = f"S{s.numero}_I{t1.instancia}"
            g_ir = _melhor(t1, cortes_ir,
                           penal=lambda g: 0.0 if "MOCO" in " ".join(g[0].tipo) + g[0].descricao.upper() else 0.5)
            g_cine = _melhor(t1, cortes_cine)
            g_lge = _melhor(t1, cortes_psir,
                            penal=lambda g: 0.5 if "SINGLE" in g[0].descricao.upper() else 0.0)
            faltam = [n for n, g in (("IR", g_ir), ("cine", g_cine)) if g is None]
            if exigir_lge and g_lge is None:
                faltam.append("PSIR")
            if faltam:
                log(f"  {nome} ({s.descricao}): sem {', '.join(faltam)} no mesmo corte; ignorado")
                continue
            cine = sorted(g_cine, key=lambda i: (i.trigger or 0, i.instancia))
            grade = grade_no_plano(t1, centro_cardiaco(cine))
            pts = grade.pontos()
            arr_t1 = amostrar(t1, t1.pixels(), pts)
            arr_cine = _fases_fixas(np.stack([amostrar(i, i.pixels(), pts) for i in cine]))
            tis = np.array([i.ti for i in g_ir], dtype=np.float32)
            arr_ir, tis = _ir_fixas(np.stack([amostrar(i, i.pixels(), pts) for i in g_ir]), tis)
            masc = dentro(t1, pts) & dentro(cine[0], pts) & dentro(g_ir[0], pts)
            trio = {
                "cine": arr_cine, "ir": arr_ir, "ti": tis, "t1": arr_t1,
                **{f"grade_{k}": v for k, v in grade.como_dict().items()},
                "dist_cine_mm": np.float32(distancia_planos(t1, cine[0])[1]),
                "dist_ir_mm": np.float32(distancia_planos(t1, g_ir[0])[1]),
            }
            info = {"nome": nome, "serie_t1": s.descricao, "serie_cine": cine[0].descricao,
                    "serie_ir": g_ir[0].descricao, "t1_ref": t1, "cine_ref": cine[0]}
            if g_lge is not None:
                lge = g_lge[0]
                trio["lge"] = amostrar(lge, lge.pixels(), pts)
                masc = masc & dentro(lge, pts)
                trio["dist_lge_mm"] = np.float32(distancia_planos(t1, lge)[1])
                info["serie_lge"] = lge.descricao
            trio["mascara"] = masc
            info["paciente"] = codigo_paciente(t1.paciente, t1.estudo_uid)
            trio["_info"] = info
            log(f"  {nome}: T1 '{s.descricao}' + cine '{info['serie_cine']}' "
                f"({trio['dist_cine_mm']:.1f} mm) + IR '{info['serie_ir']}'"
                + (f" + LGE '{info['serie_lge']}' ({trio['dist_lge_mm']:.1f} mm)" if "lge" in trio else ""))
            trios.append(trio)
    return trios


def salvar_trios(trios, saida: str, exame_cod: str) -> list[dict]:
    os.makedirs(saida, exist_ok=True)
    linhas = []
    for k, t in enumerate(trios):
        info = t["_info"]
        arq = f"{exame_cod}_{k:02d}.npz"
        np.savez_compressed(os.path.join(saida, arq),
                            **{a: b for a, b in t.items() if not a.startswith("_")})
        linhas.append({"arquivo": arq, "paciente": info["paciente"], "exame": exame_cod,
                       "corte": info["nome"], "serie_t1": info["serie_t1"],
                       "serie_lge": info.get("serie_lge", "")})
    return linhas


def parear_lote(pastas: list[str], saida: str, log=print) -> str:
    """Pareia vários exames (uma pasta por exame) e escreve manifesto.csv."""
    todas = []
    for p in pastas:
        log(f"Exame {p}")
        trios = parear_exame(p, exigir_lge=True, log=log)
        if not trios:
            continue
        cod = hashlib.sha256(os.path.abspath(p).encode()).hexdigest()[:10]
        todas += salvar_trios(trios, saida, cod)
    man = os.path.join(saida, "manifesto.csv")
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arquivo", "paciente", "exame", "corte",
                                          "serie_t1", "serie_lge", "divisao"])
        w.writeheader()
        for l in todas:
            l["divisao"] = divisao_por_paciente(l["paciente"])
            w.writerow(l)
    log(f"{len(todas)} trios em {man}")
    return man


def divisao_por_paciente(cod: str, frac_val=0.1, frac_teste=0.15) -> str:
    """Divisão determinística por paciente (o mesmo paciente nunca cai em dois grupos)."""
    x = int(cod[:8], 16) / 0xFFFFFFFF
    if x < frac_teste:
        return "teste"
    if x < frac_teste + frac_val:
        return "val"
    return "treino"
