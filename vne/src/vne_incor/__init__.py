"""Realce tardio virtual (VNE) do InCor.

Reprodução aberta da ideia de Zhang et al. (Circulation 2021;144:589 e 2022;146:1492):
um gerador condicional que recebe cine SA, imagens ponderadas em inversão do MOLLI
e o mapa T1 nativo do mesmo corte e devolve uma imagem com contraste de realce tardio.
Nenhum peso ou código de Oxford é usado aqui.
"""
__version__ = "0.1.0"

# Tamanhos fixos da entrada da rede (o ONNX do navegador usa os mesmos)
N_FASES = 25        # fases do cine reamostradas
N_IR = 8            # imagens do MOLLI 5(3)3, ordenadas por TI
TAM = 128           # pixels da grade de saída
PIXEL_MM = 1.5      # espaçamento da grade de saída (mm)
