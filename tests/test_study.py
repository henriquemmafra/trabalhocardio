import csv
import math
import os

import numpy as np
import pytest

from cardiometry import study
from tests.phantom import make_exam


@pytest.fixture(scope='module')
def exam(tmp_path_factory):
    root = tmp_path_factory.mktemp('dicom')
    annos = tmp_path_factory.mktemp('annos')
    expected = make_exam(str(root), str(annos))
    return str(root), str(annos), expected


def _by_param(rows):
    return {r['parametro']: r['valor'] for r in rows}


def test_scan_classifies_series(exam):
    root, annos, _ = exam
    exams = study.scan(root, annos)
    assert len(exams) == 1 and exams[0].label == 'exame01'
    kinds = sorted(s.kind for s in exams[0].series.values())
    assert kinds == ['lge', 'mapping', 'mapping', 'sax']


def test_calculate(exam, tmp_path):
    root, annos, expected = exam
    out = tmp_path / 'res.csv'
    rows = study.calculate(root, annos, str(out))
    v = _by_param(rows)
    assert v['LVEF'] == pytest.approx(expected['EF'], abs=0.5)
    # analytic: 4 slices x pi r^2 x pixel^2 x thickness; mass with 1.05 g/ml
    assert v['LVEDV'] == pytest.approx(4 * math.pi * 20**2 * 1.5**2 * 8 / 1000, rel=0.005)
    assert v['LVM'] == pytest.approx(1.05 * 4 * math.pi * (26**2 - 20**2) * 1.5**2 * 8 / 1000,
                                     rel=0.01)  # lv_myo built from endo + epi
    assert v['T1 global'] == pytest.approx(1000, abs=1)
    assert v['T1 pós global'] == pytest.approx(450, abs=1)
    assert v['Realce 5SD'] == pytest.approx(8.64, abs=0.3)
    assert out.exists() and (tmp_path / 'res_log.csv').exists()
    log = list(csv.DictReader(open(tmp_path / 'res_log.csv')))
    assert all(e.startswith(('T1', 'ECV', 'realce')) for e in log[0]['erros'].split(' | ') if e)


def test_calculate_matches_direct_cardiometry(exam, tmp_path):
    from cardiometry.image import SAX
    root, annos, _ = exam
    rows = study.calculate(root, annos, str(tmp_path / 'r.csv'))
    paths = [os.path.join(root, 'exame01', f) for f in os.listdir(os.path.join(root, 'exame01'))
             if f.startswith('sax')]
    sax = SAX.from_paths(paths, annos)
    assert _by_param(rows)['LVEDV'] == pytest.approx(sax.LV.EDV.value)


def test_icc_and_agreement():
    rng = np.random.default_rng(1)
    a = rng.normal(150, 40, 50)
    assert study.icc_3_1(a, a + 2)[0] == pytest.approx(1.0)     # constant bias: consistency ICC = 1
    b = a + rng.normal(0, 40, 50)
    icc, lo, hi = study.icc_3_1(a, b)
    assert 0.2 < icc < 0.8 and lo < icc < hi
    s = study.agreement(a, a + 2)
    assert s['vies'] == pytest.approx(-2) and s['MAD'] == pytest.approx(2)


def test_icc_matches_reference_example():
    # Shrout & Fleiss (1979) example, raters 1 and 2: ICC(3,1) computed with pingouin = 0.7454
    x1 = [9, 6, 8, 7, 10, 6]
    x2 = [2, 1, 4, 1, 5, 2]
    assert study.icc_3_1(x1, x2)[0] == pytest.approx(0.7454, abs=1e-3)


def test_compare_with_wide_br_reference(exam, tmp_path):
    root, annos, _ = exam
    res = tmp_path / 'res.csv'
    rows = study.calculate(root, annos, str(res))
    # reference in "Excel BR" style: one column per parameter, ';' and decimal comma
    ref = tmp_path / 'ref.csv'
    v = _by_param(rows)
    with open(ref, 'w', encoding='utf-8-sig') as f:
        f.write('exame;LVEDV;LVEF\n')
        f.write(f"exame01;{str(round(v['LVEDV'] + 1, 2)).replace('.', ',')};"
                f"{str(round(v['LVEF'], 2)).replace('.', ',')}\n")
    stats = study.compare(str(res), str(ref), str(tmp_path / 'cmp'), min_n=1)
    s = {r['parametro']: r for r in stats}
    assert s['LVEDV']['vies'] == pytest.approx(-1, abs=0.01)
    assert (tmp_path / 'cmp' / 'estatisticas.csv').exists()
    assert (tmp_path / 'cmp' / 'LVEDV.png').exists()


def test_cli(exam, tmp_path):
    root, annos, _ = exam
    out = tmp_path / 'r.csv'
    study.main(['calcular', root, '-c', annos, '-o', str(out), '--excel-br'])
    text = out.read_text(encoding='utf-8-sig')
    assert text.startswith('exame;grupo;parametro') and ',' in text
    study.main(['modelo', str(out), '-o', str(tmp_path / 'ref.csv')])
    assert (tmp_path / 'ref.csv').read_text().startswith('exame,')


def test_long_axis_biplane_and_aha(tmp_path):
    root, annos = tmp_path / 'd', tmp_path / 'a'
    make_exam(str(root), str(annos), lax=True)
    kinds = sorted(s.kind for s in study.scan(str(root), str(annos))[0].series.values())
    assert kinds == ['lax2ch', 'lax4ch', 'lge', 'mapping', 'mapping', 'sax']
    rows = study.calculate(str(root), str(annos), str(tmp_path / 'r.csv'))
    v = _by_param(rows)
    log = list(csv.DictReader(open(tmp_path / 'r_log.csv')))
    errors = [e for e in log[0]['erros'].split(' | ') if e]
    assert 'T1 pós AHA: falta o ponto de inserção do VD (sax_ref) nos mapas' in errors
    assert not [e for e in errors if not e.startswith(('T1 pós AHA', 'ECV', 'realce'))], errors
    assert v['Biplanar LVEDV'] > v['Biplanar LVESV'] > 0
    assert v['4CH LAMAX'] > 0 and 'Biplanar LAMAX' in v
    # no lv_lax_epi in the phantom: no long-axis mass rows (upstream returned minus the volume)
    assert not [p for p in v if p in ('4CH LVM', '2CH LVM', 'Biplanar LVM') or 'LVM/' in p
                and not p.startswith('LVM')]
    aha = {p for p in v if p.startswith('T1 AHA')}
    assert aha == {f'T1 AHA {k}' for k in [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]}
    assert all(v[p] == pytest.approx(1000, abs=1) for p in aha)


ECV_EXPECTED = (1 - 0.45) * (1 / 450 - 1 / 1000) / (1 / 300 - 1 / 1600) * 100


def test_ecv_with_lab_hematocrit(exam, tmp_path):
    root, annos, _ = exam
    hct = tmp_path / 'hct.csv'
    hct.write_text('exame;hematocrito\nexame01;45\n')
    study.main(['calcular', root, '-c', annos, '-o', str(tmp_path / 'r.csv'),
                '--hematocrito', str(hct)])
    v = _by_param(study.read_table(str(tmp_path / 'r.csv')))
    assert v['T1 sangue'] == pytest.approx(1600, abs=1)
    assert v['T1 pós sangue'] == pytest.approx(300, abs=1)
    assert v['ECV'] == pytest.approx(ECV_EXPECTED, abs=0.2)
    assert v['Hct'] == pytest.approx(45)


def test_ecv_synthetic_hematocrit(exam, tmp_path):
    root, annos, _ = exam
    rows = study.calculate(root, annos, str(tmp_path / 'r.csv'), synthetic_hct=True)
    v = _by_param(rows)
    h = 866.0 / 1600 - 0.1232
    assert v['Hct'] == pytest.approx(h * 100, abs=0.1)
    expected = (1 - h) * (1 / 450 - 1 / 1000) / (1 / 300 - 1 / 1600) * 100
    assert v['ECV'] == pytest.approx(expected, abs=0.2)


def test_lge_auto_reference(exam, tmp_path):
    root, annos, _ = exam
    plain = _by_param(study.calculate(root, annos, str(tmp_path / 'a.csv')))
    assert 'Realce FWHM' not in plain            # no lge_ref drawn in the phantom
    auto = _by_param(study.calculate(root, annos, str(tmp_path / 'b.csv'), lge_auto_ref=True))
    # bright block covers x 70-80, rows 30-66 of the ring between r=20 and r=26 around 48,48:
    # the lateral wall from x=70 to 74; both methods should find a similar small scar
    scar = 8.64  # % of the ring covered by the block, computed analytically
    assert auto['Realce FWHM'] == pytest.approx(scar, abs=0.3)
    assert auto['Realce 5SD'] == pytest.approx(scar, abs=0.3)
    assert plain['Realce 5SD'] == pytest.approx(scar, abs=0.3)
