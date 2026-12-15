import csv
import glob
import os
import sys

import numpy as np
import pydicom
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from sintetico import ALVO, criar_exame  # noqa: E402

from vne_incor import N_FASES, N_IR, TAM, normalizar
from vne_incor.parear import divisao_por_paciente, parear_exame, parear_lote


def _pico(a):
    """Centroide do disco claro (pixels acima de 80% do máximo)."""
    i, j = np.nonzero(a > 0.8 * a.max())
    return np.array([i.mean(), j.mean()])


def test_pareamento_alinha_series_com_fov_diferentes(tmp_path):
    criar_exame(str(tmp_path / "ex"))
    trios = parear_exame(str(tmp_path / "ex"), log=lambda *a: None)
    assert len(trios) == 1  # o mapa pós-contraste fica de fora
    t = trios[0]
    assert t["cine"].shape == (N_FASES, TAM, TAM)
    assert t["ir"].shape == (N_IR, TAM, TAM)
    assert list(t["ti"]) == sorted(t["ti"])
    # o disco do ALVO cai no mesmo pixel em todas as séries
    ref = _pico(t["t1"])
    for a in (t["ir"][0], t["cine"][0], t["lge"]):
        assert np.abs(_pico(a) - ref).max() <= 1.0
    # coordenadas da grade corretas e grade centrada no coração (o anel que pulsa)
    i, j = ref
    pos = t["grade_origem"] + j * t["grade_mm"] * t["grade_linha"] + i * t["grade_mm"] * t["grade_coluna"]
    assert np.linalg.norm(pos[:2] - ALVO[:2]) < 1.5
    meio = t["grade_origem"] + (TAM - 1) / 2 * t["grade_mm"] * (t["grade_linha"] + t["grade_coluna"])
    assert np.linalg.norm(meio[:2] - ALVO[:2]) < 10


def test_sem_psir_so_na_inferencia(tmp_path):
    criar_exame(str(tmp_path / "ex"), com_psir=False)
    assert parear_exame(str(tmp_path / "ex"), log=lambda *a: None) == []
    assert len(parear_exame(str(tmp_path / "ex"), exigir_lge=False, log=lambda *a: None)) == 1


def test_lote_e_divisao_por_paciente(tmp_path):
    criar_exame(str(tmp_path / "a"))
    man = parear_lote([str(tmp_path / "a")], str(tmp_path / "d"), log=lambda *a: None)
    linhas = list(csv.DictReader(open(man)))
    assert len(linhas) == 1 and linhas[0]["divisao"] in {"treino", "val", "teste"}
    z = np.load(tmp_path / "d" / linhas[0]["arquivo"])
    assert "Fulano" not in str(dict(z)) and "123456" not in linhas[0]["paciente"]
    assert divisao_por_paciente("abcdef123456") == divisao_por_paciente("abcdef123456")


def test_normalizacao(tmp_path):
    criar_exame(str(tmp_path / "ex"))
    t = parear_exame(str(tmp_path / "ex"), log=lambda *a: None)[0]
    cine, ir, t1 = normalizar.entradas(t)
    y = normalizar.alvo(t)
    assert t1.shape == (1, TAM, TAM) and y.shape == (1, TAM, TAM)
    assert 0 <= t1.min() and t1.max() <= 1.5 and -0.2 <= y.min() and y.max() <= 1.5


def test_anonimizar_mantem_ligacoes(tmp_path):
    from vne_incor.anonimizar import anonimizar_pasta
    criar_exame(str(tmp_path / "ex"))
    anonimizar_pasta(str(tmp_path / "ex"), str(tmp_path / "an"), "VNE0001", "segredo", log=lambda *a: None)
    arqs = glob.glob(str(tmp_path / "an" / "*" / "*.dcm"))
    assert arqs
    for a in arqs:
        ds = pydicom.dcmread(a)
        assert ds.PatientName == "VNE0001" and "PatientBirthDate" not in ds
    assert len({pydicom.dcmread(a).StudyInstanceUID for a in arqs}) == 1
    assert len(parear_exame(str(tmp_path / "an"), log=lambda *a: None)) == 1


torch = pytest.importorskip("torch")


def test_treino_exporta_onnx_e_infere(tmp_path):
    from vne_incor.inferir import inferir_exame
    from vne_incor.onnx_io import exportar
    from vne_incor.treino import treinar
    for k in range(2):
        criar_exame(str(tmp_path / f"e{k}"), z=k * 10.0)
    man = parear_lote([str(tmp_path / "e0"), str(tmp_path / "e1")], str(tmp_path / "d"), log=lambda *a: None)
    txt = open(man).read().replace(",val", ",treino").replace(",teste", ",treino")
    open(man, "w").write(txt)
    pt = treinar(str(tmp_path / "d"), str(tmp_path / "m"), epocas=1, lote=2, base=4, repetir=1,
                 disp="cpu", log=lambda *a: None)
    onnx = exportar(pt, str(tmp_path / "m" / "vne.onnx"))
    arqs = inferir_exame(str(tmp_path / "e0"), onnx, str(tmp_path / "out"), log=lambda *a: None)
    ds = pydicom.dcmread(arqs[0])
    assert ds.Rows == TAM and "NAO DIAGNOSTICO" in ds.SeriesDescription
    assert [float(v) for v in ds.PixelSpacing] == [1.5, 1.5]
