"""Normalização das entradas e do alvo (a mesma no treino, na inferência e no CineDeck).

Tudo é relativo ao próprio corte, porque o VNE não tem unidade física: o que importa
é o contraste miocárdio x sangue x realce, como no PSIR.
  t1   : ms / 2000, cortado em [0, 1.5]
  ir   : / percentil 99 das 8 imagens (dentro da máscara)
  cine : / percentil 99 das fases (dentro da máscara)
  lge  : (x - p1) / (p99 - p1)  -> ~[0, 1]
"""
from __future__ import annotations

import numpy as np


def _pct(a: np.ndarray, m: np.ndarray, q: float) -> float:
    v = a[..., m > 0] if m is not None and m.any() else a.reshape(-1)
    return float(np.percentile(v, q))


def entradas(trio: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = trio.get("mascara")
    t1 = np.clip(trio["t1"] / 2000.0, 0, 1.5).astype(np.float32)[None]
    ir = (trio["ir"] / max(_pct(trio["ir"], m, 99), 1e-6)).astype(np.float32)
    cine = (trio["cine"] / max(_pct(trio["cine"], m, 99), 1e-6)).astype(np.float32)
    if m is not None:
        mf = m.astype(np.float32)
        t1, ir, cine = t1 * mf, ir * mf, cine * mf
    return cine, ir, t1


def alvo(trio: dict) -> np.ndarray:
    m = trio.get("mascara")
    lo, hi = _pct(trio["lge"], m, 1), _pct(trio["lge"], m, 99)
    y = np.clip((trio["lge"] - lo) / max(hi - lo, 1e-6), -0.2, 1.5).astype(np.float32)
    return y[None]
