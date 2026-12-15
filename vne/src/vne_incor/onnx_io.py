"""Exportação para ONNX (navegador/CineDeck) e execução com onnxruntime."""
from __future__ import annotations

import numpy as np

from . import N_FASES, N_IR, TAM


def exportar(pt: str, saida: str) -> str:
    import torch

    from .treino import carregar_gerador
    G = carregar_gerador(pt)
    x = (torch.zeros(1, N_FASES, TAM, TAM), torch.zeros(1, N_IR, TAM, TAM), torch.zeros(1, 1, TAM, TAM))
    torch.onnx.export(G, x, saida, input_names=["cine", "ir", "t1"], output_names=["vne"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={k: {0: "lote"} for k in ("cine", "ir", "t1", "vne")})
    # confere ONNX x PyTorch
    import onnxruntime as ort
    s = ort.InferenceSession(saida, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    xs = [rng.random(a.shape, dtype=np.float32) for a in x]
    y_onnx = s.run(None, dict(zip(["cine", "ir", "t1"], xs)))[0]
    with torch.no_grad():
        y_pt = G(*[torch.from_numpy(a) for a in xs]).numpy()
    dif = float(np.abs(y_onnx - y_pt).max())
    if dif > 1e-3:
        raise RuntimeError(f"ONNX difere do PyTorch: {dif}")
    return saida


class ModeloONNX:
    def __init__(self, caminho: str):
        import onnxruntime as ort
        self.s = ort.InferenceSession(caminho, providers=["CPUExecutionProvider"])

    def __call__(self, cine, ir, t1) -> np.ndarray:
        return self.s.run(None, {"cine": cine[None], "ir": ir[None], "t1": t1[None]})[0][0, 0]
