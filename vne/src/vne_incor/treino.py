"""Treino do VNE (GAN condicional: L1 mascarada + adversarial LSGAN + VGG opcional)."""
from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import normalizar
from .modelo import DiscriminadorPatch, GeradorVNE, PerdaVGG, condicao_disc, contar_parametros


def ler_manifesto(pasta: str, divisao: str | None = None) -> list[dict]:
    with open(os.path.join(pasta, "manifesto.csv"), newline="") as f:
        linhas = list(csv.DictReader(f))
    return [l for l in linhas if divisao is None or l["divisao"] == divisao]


def carregar_npz(caminho: str) -> dict:
    with np.load(caminho) as z:
        return {k: z[k] for k in z.files}


class TriosVNE(Dataset):
    def __init__(self, pasta, linhas, aumentar=False, repetir=1):
        self.pasta, self.linhas, self.aumentar, self.repetir = pasta, linhas, aumentar, repetir
        self.cache = {}

    def __len__(self):
        return len(self.linhas) * self.repetir

    def _item(self, k):
        if k not in self.cache:
            t = carregar_npz(os.path.join(self.pasta, self.linhas[k]["arquivo"]))
            cine, ir, t1 = normalizar.entradas(t)
            y = normalizar.alvo(t)
            m = t["mascara"].astype(np.float32)[None]
            self.cache[k] = (cine, ir, t1, y, m)
        return self.cache[k]

    def __getitem__(self, idx):
        arrs = [a.copy() for a in self._item(idx % len(self.linhas))]
        if self.aumentar:
            rng = np.random.default_rng()
            k = int(rng.integers(4))
            arrs = [np.rot90(a, k, axes=(1, 2)) for a in arrs]
            if rng.random() < 0.5:
                arrs = [a[:, :, ::-1] for a in arrs]
            # variação de ganho só nas entradas de intensidade relativa
            arrs[0] = arrs[0] * rng.uniform(0.85, 1.15)
            arrs[1] = arrs[1] * rng.uniform(0.85, 1.15)
            # cine em outra fase inicial (o ciclo é circular)
            arrs[0] = np.roll(arrs[0], int(rng.integers(arrs[0].shape[0])), axis=0)
        return [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in arrs]


def l1_mascarada(a, b, m):
    return (torch.abs(a - b) * m).sum() / m.sum().clamp_min(1.0)


def dispositivo(nome: str = "auto") -> torch.device:
    if nome != "auto":
        return torch.device(nome)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def treinar(dados: str, saida: str, epocas=200, lote=8, lr=2e-4, peso_l1=50.0, peso_adv=1.0,
            peso_vgg=0.0, base=12, disp="auto", repetir=4, trabalhadores=0, log=print):
    os.makedirs(saida, exist_ok=True)
    dev = dispositivo(disp)
    tr, va = ler_manifesto(dados, "treino"), ler_manifesto(dados, "val")
    if not tr:
        raise SystemExit("Nenhum trio de treino no manifesto.")
    log(f"{len(tr)} trios de treino, {len(va)} de validação; dispositivo {dev}")
    dl = DataLoader(TriosVNE(dados, tr, True, repetir), batch_size=lote, shuffle=True,
                    num_workers=trabalhadores, drop_last=len(tr) * repetir > lote)
    dlv = DataLoader(TriosVNE(dados, va), batch_size=lote) if va else None

    G, D = GeradorVNE(base=base).to(dev), DiscriminadorPatch().to(dev)
    log(f"gerador {contar_parametros(G)/1e6:.2f} M parâmetros")
    vgg = PerdaVGG().to(dev) if peso_vgg > 0 else None
    oG = torch.optim.Adam(G.parameters(), lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr, betas=(0.5, 0.999))
    melhor, hist = float("inf"), []
    cfg = dict(base=base, epocas=epocas, lote=lote, lr=lr, peso_l1=peso_l1, peso_adv=peso_adv, peso_vgg=peso_vgg)
    json.dump(cfg, open(os.path.join(saida, "config.json"), "w"), indent=1)

    for ep in range(1, epocas + 1):
        G.train(); D.train()
        t0, soma = time.time(), {"l1": 0.0, "adv": 0.0, "d": 0.0, "n": 0}
        for cine, ir, t1, y, m in dl:
            cine, ir, t1, y, m = (a.to(dev) for a in (cine, ir, t1, y, m))
            cond = condicao_disc(cine, t1)
            falso = G(cine, ir, t1)
            # discriminador
            oD.zero_grad()
            pr, pf = D(cond, y * m), D(cond, falso.detach() * m)
            ld = 0.5 * (F.mse_loss(pr, torch.ones_like(pr)) + F.mse_loss(pf, torch.zeros_like(pf)))
            ld.backward(); oD.step()
            # gerador
            oG.zero_grad()
            pf = D(cond, falso * m)
            ladv = F.mse_loss(pf, torch.ones_like(pf))
            l1 = l1_mascarada(falso, y, m)
            lg = peso_l1 * l1 + peso_adv * ladv
            if vgg is not None:
                lg = lg + peso_vgg * vgg(falso * m, y * m)
            lg.backward(); oG.step()
            soma["l1"] += l1.item(); soma["adv"] += ladv.item(); soma["d"] += ld.item(); soma["n"] += 1
        n = max(soma["n"], 1)
        reg = {"epoca": ep, "l1_treino": soma["l1"] / n, "adv": soma["adv"] / n, "disc": soma["d"] / n,
               "seg": round(time.time() - t0, 1)}
        if dlv is not None:
            reg["l1_val"] = avaliar_l1(G, dlv, dev)
        hist.append(reg)
        crit = reg.get("l1_val", reg["l1_treino"])
        if crit < melhor:
            melhor = crit
            torch.save({"gerador": G.state_dict(), "config": cfg, "epoca": ep}, os.path.join(saida, "melhor.pt"))
        torch.save({"gerador": G.state_dict(), "disc": D.state_dict(), "config": cfg, "epoca": ep},
                   os.path.join(saida, "ultimo.pt"))
        log("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in reg.items()))
    with open(os.path.join(saida, "historico.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[-1].keys()))
        w.writeheader(); w.writerows(hist)
    return os.path.join(saida, "melhor.pt")


@torch.no_grad()
def avaliar_l1(G, dl, dev) -> float:
    G.eval()
    s, n = 0.0, 0
    for cine, ir, t1, y, m in dl:
        cine, ir, t1, y, m = (a.to(dev) for a in (cine, ir, t1, y, m))
        s += l1_mascarada(G(cine, ir, t1), y, m).item() * len(y); n += len(y)
    return s / max(n, 1)


def carregar_gerador(pt: str, dev="cpu") -> GeradorVNE:
    ck = torch.load(pt, map_location=dev, weights_only=False)
    G = GeradorVNE(base=ck["config"].get("base", 12))
    G.load_state_dict(ck["gerador"])
    return G.eval()
