# Cardiometry no estudo de validação do InCor

Este repositório é um fork do [Cardiometry](https://github.com/ammannc/cardiometry)
(Ammann et al., *Eur Radiol Cardiovasc Thorac* 2026; licença MIT). Ele acrescenta o que o
estudo precisa: roda o Cardiometry em todos os exames de uma pasta e compara os resultados
com uma referência usando a mesma estatística do artigo original (Bland-Altman, MAD e
ICC(3,1)).

## Instalação

Requer Python 3.10 ou mais recente.

```bash
pip install "git+https://github.com/henriquemmafra/trabalhocardio.git@cvi42-import"
```

Para atualizar depois, rode o mesmo comando com `--upgrade --force-reinstall`.

## 1. Calcular todos os exames

```bash
cardiometry-estudo calcular PASTA_DICOM -c PASTA_CONTORNOS -o resultados.csv --excel-br
```

- `PASTA_DICOM`: pasta com os exames. Pode ter um exame por subpasta (o nome da subpasta vira
  o identificador do exame) ou o CD exportado do PACS como está.
- `PASTA_CONTORNOS`: pasta exportada pelo CineDeck, no formato `<StudyInstanceUID>/<SOPInstanceUID>.json`.
  Se os contornos estiverem dentro da própria pasta dos DICOMs, pode omitir `-c`.
- `--excel-br`: grava com `;` e vírgula decimal, para abrir direto no Excel em português.

O programa encontra sozinho as séries contornadas e decide o que calcular:

| Série contornada | Medidas |
|---|---|
| Cine eixo curto (VE e/ou VD) | VDF, VSF, VS, FE, DC, IC e massa, indexados por SC e altura |
| Cine 2C e 4C (VE, AE, AD, VD) | monoplanar por área-comprimento, biplanar quando há 2C e 4C, FAC do VD |
| Mapas T1, T1 pós e T2 | média global e segmentos AHA |
| Realce tardio (PSIR) | % e volume de realce por 5SD e FWHM (mude com `--realce 6SD,FWHM`) |

### ECV

Quando o exame tem mapa T1 pré e pós contornados, sai também o ECV global:

ECV = (1 − Ht) × (1/T1 miocárdio pós − 1/T1 miocárdio pré) / (1/T1 sangue pós − 1/T1 sangue pré)

- O T1 do miocárdio é o valor global do Cardiometry, com a mesma margem de 5% do endo e do epi.
- O T1 do sangue é a média dentro do contorno do endocárdio reduzido à metade, em torno do
  centro, para deixar papilares e borda de fora. Os dois valores também vão para a tabela.
- Hematócrito do laboratório: `--hematocrito hct.csv`, com as colunas `exame;hematocrito`
  (em % ou fração).
- Sem hematócrito: `--hct-sintetico` usa Ht = 866,0 / T1 sangue − 0,1232 (Treibel et al.,
  JCMR 2016; Siemens 1,5 T, MOLLI). A coluna `serie` informa se o Ht foi do laboratório ou
  sintético.

### Realce tardio

O método é o do Cardiometry (nSD a partir do miocárdio remoto e FWHM a partir do máximo do
realce). Cada um precisa de uma região de referência no corte: `myo_ref` (remoto) para o nSD e
`lge_ref` (realce) para o FWHM. Se o export não trouxer essas regiões, `--realce-ref-auto` cria:

- remoto: o setor de 60° do miocárdio com o sinal médio mais baixo;
- realce: o próprio miocárdio (o FWHM usa o máximo dentro dele).

A referência automática do FWHM é sensível a qualquer pixel de sangue que fique dentro do
contorno do miocárdio, porque o máximo sobe. Para o artigo, o ideal é o leitor desenhar as
regiões, e a referência automática fica para conferência.

Também sai um `resultados_log.csv`, com o que foi calculado em cada exame e o motivo de qualquer
medida que faltou. Por exemplo, os segmentos AHA dos mapas precisam do VE contornado no
cine 4C (para saber se o corte é basal, médio ou apical) e do ponto de inserção do VD no mapa.

Se o export não trouxer o miocárdio (`lv_myo`), ele é montado a partir do endo e do epi. Sem
isso, a massa sairia zero e os mapas e o realce sairiam vazios.

## 2. Montar a planilha de referência

```bash
cardiometry-estudo modelo resultados.csv -o referencia.csv --excel-br
```

Gera uma planilha com uma linha por exame e uma coluna por parâmetro, com os mesmos nomes do
Cardiometry, para preencher com os valores da referência (cvi42, syngo.via, outro leitor etc.).
Colunas vazias são ignoradas. Também aceita o formato longo, com as colunas `exame;parametro;valor`.

## 3. Comparar

```bash
cardiometry-estudo comparar resultados.csv referencia.csv -o comparacao --nome-b cvi42 --excel-br
```

Na pasta `comparacao/` ficam:

- `estatisticas.csv`: uma linha por parâmetro com n, média ± DP de cada método, viés, DP da
  diferença, limites de concordância de 95%, viés percentual, MAD (média ± DP, mín e máx) e
  ICC(3,1) com IC 95%.
- `pares.csv`: os valores pareados de cada exame, para conferir casos discrepantes.
- Um gráfico de Bland-Altman (PNG) por parâmetro.

Por padrão, só entram parâmetros com pelo menos 3 exames; mude com `--min-n`.

## Mudanças em relação ao Cardiometry original

- Lê DICOM comprimido em JPEG lossless, que é o formato dos CDs exportados pelo PACS.
- Aceita cortes de mapa com angulações diferentes (basal e médio planejados separadamente).
  Para desligar, use `AllowNonParallel = 0` no `config.ini`.
- Reconhece o T1 pós-contraste por descrições em português ("POS GD", "pós").
- Aceita exames anonimizados sem nome ou data de nascimento.
- Corrige o FAC do VD no eixo longo: o original pedia atributos que não existiam.
- No eixo longo, a massa do VE só sai quando há epicárdio contornado. O original dava massa
  negativa nesses casos.
- Valva sem ponta marcada (o CineDeck não marca) deixou de gerar aviso: o volume da valva fica zero.
- Importa contornos do cvi42 (`cardiometry-cvi42`), mas essa parte ainda não foi validada
  com um export real.

## Dados de pacientes

Nunca coloque DICOMs, contornos ou planilhas com dados de pacientes neste repositório. Ele
guarda só o código.
