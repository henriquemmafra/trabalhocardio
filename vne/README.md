# vne-incor: realce tardio virtual (pesquisa)

Reprodução aberta da ideia do *Virtual Native Enhancement* (VNE) de Oxford: gerar, **sem
gadolínio**, uma imagem com contraste de realce tardio a partir do cine SA e do MOLLI
nativo do mesmo corte. Nenhum código nem peso de Oxford é usado. Eles não publicaram
nenhum dos dois, e o método tem patente (WO2021/044153).

> **Uso exclusivo em pesquisa. Não serve para diagnóstico.** A série gerada se chama
> `VNE pesquisa - NAO DIAGNOSTICO`. Não há modelo treinado neste repositório.

## O método (Zhang et al.)

| | Zhang 2021, Circulation 144:589 (HCM) | Zhang 2022, Circulation 146:1492 (IAM crônico) |
|---|---|---|
| Entradas | cine SA (ciclo), imagens IR do ShMOLLI, mapa T1 nativo | as mesmas |
| Alvo | PSIR > 10 min após Gd | PSIR |
| Rede | GAN condicional; gerador = 3 U-Nets (uma por entrada) fundidas por um bloco final; perda adversarial + VGG perceptual | a mesma, com perda L1 e um 2º discriminador (nitidez) |
| Dados | HCMR, 28 centros: 1.075 pac. / 2.695 trios no desenvolvimento (90/10), 124 pac. / 345 trios no teste | Oxford, 1 centro: 775 pac. / 3.002 trios no treino, 66 a 70 pac. no teste |
| Resultado | qualidade de imagem VNE > LGE; carga de realce ICC 0,77 a 0,84 (FWHM/FWQM/FWEM) | cicatriz ICC 0,94, transmuralidade ICC 0,90; por corte: sens. 77%, espec. 100% |
| Limitações | só HCM, só PSIR tardio, desalinhamento T1 x LGE | perde cicatriz subendocárdica pequena; IAM agudo excluído |

Pareamento dos cortes no artigo: |cos| entre os planos > 0,9 e distância < 4 mm, com
reamostragem para o pixel do mapa T1.

## O que este pacote faz

1. `anonimizar`: copia do exame só as séries de cine, MOLLI/T1 e PSIR. Remove nome, IDs,
   datas, médicos, instituição e as tags privadas, e troca os UIDs de forma determinística.
   Mantém a geometria, o TI e o horário de aquisição, que separa pré de pós-contraste.
2. `parear`: acha, para cada mapa T1 **nativo**, as imagens IR do MOLLI (de preferência as
   _MOCO), o corte do cine e o PSIR do mesmo plano (critério de Oxford). Reamostra tudo numa
   grade de 128 × 128 px de 1,5 mm no plano do T1, centrada no coração (pelo desvio-padrão
   temporal do cine), e grava um `.npz` por trio, sem identificação. Também grava um
   `manifesto.csv` com a divisão treino/val/teste **por paciente** (hash).
3. `treinar`: GAN condicional no estilo de Oxford.
   - Gerador: 3 U-Nets (cine com 25 fases como canais, 8 imagens IR, mapa T1) fundidas por
     uma 4ª U-Net, com ~4 M parâmetros e ~16 MB em ONNX.
   - Discriminador: PatchGAN condicional com normalização espectral.
   - Perdas: L1 mascarada, LSGAN e VGG opcional (`--peso-vgg 5`, que precisa de torchvision).
   - Aumento de dados por rotação, espelhamento, ganho e fase inicial do cine.
   - Usa GPU (CUDA ou Apple MPS) se houver.
4. `exportar`: gera um ONNX (opset 17, entradas `cine`, `ir` e `t1`, saída `vne`) e confere
   que ele bate com o PyTorch. É esse arquivo que o CineDeck vai carregar no navegador.
5. `avaliar`: compara o VNE com o PSIR real nos trios de teste (MAE, PSNR e SSIM por corte,
   com PNGs lado a lado).
6. `inferir`: gera a série DICOM do VNE para um exame, no mesmo estudo e no mesmo frame of
   reference. Assim ela abre no CineDeck ao lado do PSIR.

A comparação clínica do artigo fica para depois, com os DICOM do VNE no CineDeck e no
`cardiometry-estudo` (mesmos contornos nos dois): realce presente ou ausente por
corte/segmento (sensibilidade e especificidade, leitores cegos) e carga de realce por
FWHM/nSD (ICC e Bland-Altman).

## Fluxo no InCor

```bash
pip install "vne-incor[treino] @ git+https://github.com/henriquemmafra/trabalhocardio.git@claude/project-thread-l2p3lt#subdirectory=vne"

# 1. dentro do hospital: anonimizar (a tabela código -> paciente fica no hospital)
vne-incor anonimizar /pacs/exame123 anon/VNE0001 --codigo VNE0001 --segredo "frase-do-projeto"

# 2. trios
vne-incor parear "anon/*" --saida dados

# 3. treino (GPU)
vne-incor treinar dados --saida modelos/v1 --epocas 200 --lote 8 --peso-vgg 5

# 4. ONNX, avaliação no teste e VNE de um exame
vne-incor exportar modelos/v1/melhor.pt --saida modelos/v1/vne.onnx
vne-incor avaliar dados --modelo modelos/v1/vne.onnx --saida aval
vne-incor inferir anon/VNE0042 --modelo modelos/v1/vne.onnx --saida vne_VNE0042
```

**Nunca** versione exames, `.npz`, `.pt` ou `.onnx` treinados com dados de pacientes
(o `.gitignore` da pasta já bloqueia esses arquivos).

## Quantos exames

No protocolo atual do InCor, o T1 nativo é feito no SA médio, no SA basal e no 4C, o que
dá cerca de 2 a 3 trios por exame, contra 3 ou mais em Oxford. Estimativa nossa, que não
vem dos artigos:

- **piloto de viabilidade:** cerca de 250 exames, 200 para treino/validação e 50 só para teste;
- **estudo para publicação:** 500 a 800 para treino e mais de 100 para teste, separados por
  paciente e de preferência por período;
- 40 a 50% dos exames com realce positivo (HCM, IAM, miocardite).

## Teste de fumaça (15/12/2026)

Rodado nos 3 exames de teste: `anonimizar`, `parear` (6 trios: 5 SA e 1 4C), `treinar`
(15 épocas na CPU, 50 s), `exportar`, `avaliar` e `inferir`. O pipeline funciona de ponta a
ponta. Com 5 trios de treino, a saída é uma mancha sem valor (SSIM 0,13 no exame de teste),
como esperado.

## Testes

```bash
pip install -e ".[treino]" pytest && pytest -q tests
```

Os testes usam um exame DICOM sintético com FOV, pixel e posição diferentes em cada série.
