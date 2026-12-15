"""Gerador e discriminador do VNE InCor (PyTorch).

Gerador (como em Zhang 2021): três U-Nets em paralelo, uma por modalidade
(cine com as fases como canais, imagens IR do MOLLI, mapa T1), cujos mapas de
atributos são concatenados e fundidos por uma quarta U-Net pequena que devolve
a imagem com contraste de realce tardio. Larguras pequenas para caber no
navegador via ONNX (~4 M parâmetros, ~16 MB em float32).

Discriminador: PatchGAN condicional (pix2pix) com normalização espectral, que vê
o mapa T1, a 1ª fase e o desvio-padrão temporal do cine e a imagem (real ou VNE).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import N_FASES, N_IR


class Bloco(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.InstanceNorm2d(cout, affine=True), nn.LeakyReLU(0.1),
            nn.Conv2d(cout, cout, 3, padding=1), nn.InstanceNorm2d(cout, affine=True), nn.LeakyReLU(0.1),
        )

    def forward(self, x):
        return self.c(x)


class UNet(nn.Module):
    """U-Net enxuta; profundidade 4 (128 -> 16 px)."""

    def __init__(self, cin, cout, base=16, prof=4):
        super().__init__()
        ch = [base * 2 ** k for k in range(prof)]
        self.desce = nn.ModuleList()
        c = cin
        for k in ch:
            self.desce.append(Bloco(c, k))
            c = k
        self.fundo = Bloco(c, c * 2)
        c = c * 2
        self.sobe = nn.ModuleList()
        self.red = nn.ModuleList()
        for k in reversed(ch):
            self.red.append(nn.Conv2d(c, k, 1))
            self.sobe.append(Bloco(2 * k, k))
            c = k
        self.saida = nn.Conv2d(c, cout, 1)

    def forward(self, x):
        pulos = []
        for b in self.desce:
            x = b(x)
            pulos.append(x)
            x = F.max_pool2d(x, 2)
        x = self.fundo(x)
        for red, b, p in zip(self.red, self.sobe, reversed(pulos)):
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            x = b(torch.cat([red(x), p], 1))
        return self.saida(x)


class GeradorVNE(nn.Module):
    def __init__(self, base=12, atrib=16, n_fases=N_FASES, n_ir=N_IR):
        super().__init__()
        self.cine = UNet(n_fases, atrib, base)
        self.ir = UNet(n_ir, atrib, base)
        self.t1 = UNet(1, atrib, base)
        self.fusao = UNet(3 * atrib, 1, base * 2, prof=3)

    def forward(self, cine, ir, t1):
        f = torch.cat([self.cine(cine), self.ir(ir), self.t1(t1)], 1)
        return self.fusao(F.leaky_relu(f, 0.1))


def condicao_disc(cine, t1):
    return torch.cat([t1, cine[:, :1], cine.std(1, keepdim=True)], 1)


class DiscriminadorPatch(nn.Module):
    def __init__(self, cin=4, base=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.c = nn.Sequential(
            sn(nn.Conv2d(cin, base, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(base, base * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(base * 2, base * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(base * 4, base * 4, 3, 1, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(base * 4, 1, 3, 1, 1)),
        )

    def forward(self, cond, img):
        return self.c(torch.cat([cond, img], 1))


class PerdaVGG(nn.Module):
    """Perda perceptual (VGG16 até relu3_3), como em Zhang 2021. Precisa de torchvision
    e dos pesos ImageNet (baixados uma vez de download.pytorch.org)."""

    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in f.parameters():
            p.requires_grad_(False)
        self.f = f
        self.register_buffer("media", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("dp", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        a = (a.clamp(-0.2, 1.5).repeat(1, 3, 1, 1) - self.media) / self.dp
        b = (b.clamp(-0.2, 1.5).repeat(1, 3, 1, 1) - self.media) / self.dp
        return F.l1_loss(self.f(a), self.f(b))


def contar_parametros(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
