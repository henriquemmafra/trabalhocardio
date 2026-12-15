"""Leitura de DICOM e classificação das séries necessárias para o VNE.

Classes de série reconhecidas (só pelo cabeçalho, sem depender do nome do paciente):
  cine   : SSFP retrospectivo, várias fases (TriggerTime) no mesmo corte
  t1map  : mapa T1 (ImageType contém 'T1 MAP', MONOCHROME2)
  ir     : imagens de origem do MOLLI (InversionTime, vários TI no mesmo corte)
  psir   : realce tardio PSIR (descrição com PSIR e não _MAG, ou ImageType 'R')
Pré ou pós contraste é decidido pelo horário de aquisição em relação ao primeiro
PSIR e, se faltar horário, pelo nome da série (PRE/POS/GD).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pydicom


@dataclass
class Imagem:
    caminho: str
    serie_uid: str
    serie_num: int
    descricao: str
    tipo: tuple
    ipp: np.ndarray          # ImagePositionPatient (mm)
    linha: np.ndarray        # cosseno da direção das colunas crescentes (IOP[0:3])
    coluna: np.ndarray       # IOP[3:6]
    espac: tuple             # (mm entre linhas, mm entre colunas)
    linhas: int
    colunas: int
    ti: float | None
    trigger: float | None
    hora: float | None       # segundos desde meia-noite
    instancia: int
    estudo_uid: str
    paciente: str            # PatientID; só usado para separar treino/teste, nunca gravado

    @property
    def normal(self):
        return np.cross(self.linha, self.coluna)

    @property
    def centro(self):
        return (self.ipp + self.linha * self.espac[1] * (self.colunas - 1) / 2
                + self.coluna * self.espac[0] * (self.linhas - 1) / 2)

    def pixels(self) -> np.ndarray:
        ds = pydicom.dcmread(self.caminho)
        a = ds.pixel_array.astype(np.float32)
        a = a * float(ds.get("RescaleSlope", 1) or 1) + float(ds.get("RescaleIntercept", 0) or 0)
        return a


@dataclass
class Serie:
    uid: str
    numero: int
    descricao: str
    imagens: list = field(default_factory=list)

    @property
    def tipo(self):
        return self.imagens[0].tipo

    @property
    def hora(self):
        hs = [i.hora for i in self.imagens if i.hora is not None]
        return min(hs) if hs else None


def _hora(v) -> float | None:
    if not v:
        return None
    s = str(v)
    try:
        h, m, sec = int(s[0:2]), int(s[2:4]), float(s[4:] or 0)
        return h * 3600 + m * 60 + sec
    except ValueError:
        return None


def ler_pasta(raiz: str) -> dict[str, Serie]:
    """Lê os cabeçalhos de todos os DICOM de imagem sob `raiz`."""
    series: dict[str, Serie] = {}
    for d, _, arqs in os.walk(raiz):
        for a in arqs:
            p = os.path.join(d, a)
            try:
                ds = pydicom.dcmread(p, stop_before_pixels=True)
            except Exception:
                continue
            if "ImagePositionPatient" not in ds or "PixelSpacing" not in ds:
                continue
            if str(ds.get("PhotometricInterpretation", "")) != "MONOCHROME2":
                continue  # cópias coloridas (GSPS/RGB) não servem
            iop = np.array([float(x) for x in ds.ImageOrientationPatient])
            img = Imagem(
                caminho=p,
                serie_uid=str(ds.SeriesInstanceUID),
                serie_num=int(ds.get("SeriesNumber", 0) or 0),
                descricao=str(ds.get("SeriesDescription", "")),
                tipo=tuple(str(t).upper() for t in ds.get("ImageType", [])),
                ipp=np.array([float(x) for x in ds.ImagePositionPatient]),
                linha=iop[:3], coluna=iop[3:],
                espac=(float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])),
                linhas=int(ds.Rows), colunas=int(ds.Columns),
                ti=float(ds.InversionTime) if ds.get("InversionTime") not in (None, "") else None,
                trigger=float(ds.TriggerTime) if ds.get("TriggerTime") not in (None, "") else None,
                hora=_hora(ds.get("AcquisitionTime") or ds.get("SeriesTime")),
                instancia=int(ds.get("InstanceNumber", 0) or 0),
                estudo_uid=str(ds.get("StudyInstanceUID", "")),
                paciente=str(ds.get("PatientID", "")),
            )
            s = series.setdefault(img.serie_uid, Serie(img.serie_uid, img.serie_num, img.descricao))
            s.imagens.append(img)
    for s in series.values():
        s.imagens.sort(key=lambda i: i.instancia)
    return series


def agrupar_por_corte(imagens, tol_mm: float = 1.0):
    """Agrupa imagens com mesmo plano e posição (tolerância em mm)."""
    grupos: list[list[Imagem]] = []
    for im in imagens:
        for g in grupos:
            r = g[0]
            if abs(float(np.dot(r.normal, im.normal))) > 0.999 and \
               abs(float(np.dot(r.normal, im.ipp - r.ipp))) < tol_mm:
                g.append(im)
                break
        else:
            grupos.append([im])
    return grupos


_RE_POS = re.compile(r"\b(POS|PÓS|POST|GD|GAD|CONTR)", re.I)


def classificar(series: dict[str, Serie]) -> dict[str, list[Serie]]:
    out = {"cine": [], "t1map": [], "ir": [], "psir": []}
    for s in series.values():
        t = s.tipo
        desc = s.descricao.upper()
        if "T1 MAP" in t or desc.endswith("_T1"):
            out["t1map"].append(s)
        elif "PSIR" in desc and "_MAG" not in desc:
            out["psir"].append(s)
        elif len({i.ti for i in s.imagens if i.ti is not None}) >= 5 and \
                ("MOCO" in t or "MOCO" in desc or "T1" in desc or "MOLLI" in desc):
            out["ir"].append(s)
        elif "CINE" in desc or "RETRO" in t:
            if any(len(g) >= 10 for g in agrupar_por_corte(s.imagens)):
                out["cine"].append(s)
    return out


def e_pre_contraste(serie: Serie, psir: list[Serie]) -> bool:
    desc = serie.descricao
    hp = [p.hora for p in psir if p.hora is not None]
    if serie.hora is not None and hp:
        return serie.hora < min(hp)
    if _RE_POS.search(desc):
        return False
    return True  # sem horário e sem POS/GD no nome: assume nativo
