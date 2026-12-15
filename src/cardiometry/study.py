"""Batch evaluation and method comparison for validation studies.

Two steps, available from Python and from the ``cardiometry-estudo`` command:

1. ``calcular``: finds every exam (StudyInstanceUID) in a folder of DICOM files, finds the
   annotated series using annotations stored as ``<annos>/<StudyInstanceUID>/<SOPInstanceUID>.json``
   (the format exported by CineDeck and by ``cardiometry.io.cvi42``), runs Cardiometry on each
   of them and writes one table with all results (long format: exame, parametro, valor, unidade).

2. ``comparar``: compares those results with a reference table (another software, another
   reader, or the same reader at another time) per parameter: mean ± SD of both methods,
   Bland-Altman bias and 95% limits of agreement, mean absolute difference (MAD) and
   ICC(3,1), plus one Bland-Altman plot per parameter. These are the statistics used in the
   original Cardiometry validation (Ammann et al., Eur Radiol Cardiovasc Thorac 2026).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import traceback
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pydicom

from cardiometry import logger

# ---------------------------------------------------------------------------------------------
# step 1: batch evaluation
# ---------------------------------------------------------------------------------------------

FUNCTION_KEYS = {'lv_endo', 'lv_epi', 'lv_myo', 'rv_endo', 'rv_epi', 'lv_pamu', 'rv_pamu'}
LAX_KEYS = {'la', 'ra', 'lv_lax_endo', 'rv_lax_endo', 'lv_lax_epi', 'la_extent', 'ra_extent',
            'lv_extent'}
LGE_KEYS = {'myo_ref', 'lge_ref', 'lge_ex'}

RE_2CH = re.compile(r'2\s*ch|2\s*c\b|2\s*cam|duas', re.I)
RE_4CH = re.compile(r'4\s*ch|4\s*c\b|4\s*cam|quatro', re.I)
RE_3CH = re.compile(r'3\s*ch|lvot|via de sa', re.I)
RE_MAP = re.compile(r'map|molli|shmolli|t1|t2', re.I)
RE_LGE = re.compile(r'psir|lge|realce|tardio|late', re.I)


@dataclass
class Series:
    uid: str
    description: str
    paths: list[str] = field(default_factory=list)
    annotated: int = 0
    keys: set[str] = field(default_factory=set)
    slices: set[float] = field(default_factory=set)
    phases: set[float] = field(default_factory=set)
    image_type: str = ''

    @property
    def kind(self) -> str | None:
        """sax | lax2ch | lax4ch | lax3ch | mapping | lge | None"""
        if not self.annotated: return None
        d = self.description
        if self.keys & LAX_KEYS:
            if RE_2CH.search(d): return 'lax2ch'
            if RE_4CH.search(d): return 'lax4ch'
            if RE_3CH.search(d): return 'lax3ch'
            return 'lax4ch'
        if self.keys & LGE_KEYS: return 'lge'
        if RE_MAP.search(d) and not RE_LGE.search(d) and len(self.phases) <= 1:
            return 'mapping'
        if RE_LGE.search(d): return 'lge'
        if self.keys & FUNCTION_KEYS and len(self.phases) > 1: return 'sax'
        return None


@dataclass
class Exam:
    study_uid: str
    label: str
    series: dict[str, Series] = field(default_factory=dict)


def _annotation_keys(path: str) -> set[str]:
    with open(path) as f:
        return set(json.load(f))


def scan(dicom_root: str, annos_root: str) -> list[Exam]:
    """Find exams and series in dicom_root and the matching annotations in annos_root."""
    exams: dict[str, Exam] = {}
    for root, _, files in os.walk(dicom_root):
        for name in files:
            if name.upper() == 'DICOMDIR': continue
            path = os.path.join(root, name)
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True)
            except Exception:
                continue
            if ds.get('Modality') != 'MR' or 'SOPInstanceUID' not in ds: continue
            if 'Secondary' in getattr(ds.SOPClassUID, 'name', ''): continue
            study = str(ds.StudyInstanceUID)
            rel = os.path.relpath(path, dicom_root).split(os.sep)
            label = rel[0] if len(rel) > 1 else study
            exam = exams.setdefault(study, Exam(study, label))
            uid = str(ds.SeriesInstanceUID)
            s = exam.series.setdefault(uid, Series(uid, str(ds.get('SeriesDescription', ''))))
            s.paths.append(path)
            s.image_type = '\\'.join(ds.get('ImageType', []))
            s.slices.add(round(float(ds.get('SliceLocation', 0) or 0), 1))
            s.phases.add(round(float(ds.get('TriggerTime', 0) or 0), 0))
            anno = os.path.join(annos_root, study, f'{ds.SOPInstanceUID}.json')
            if os.path.exists(anno):
                s.annotated += 1
                s.keys |= _annotation_keys(anno)
    return sorted(exams.values(), key=lambda e: e.label)


def _rows_from_result(result, group: str, series: Series) -> list[dict]:
    from cardiometry.result import Result
    rows = []
    for key, value in Result.flatten_dict(dict(result)).items():
        m = re.match(r'^(.*?)(?: \[(.+)\])?$', key)
        name, unit = m.group(1), m.group(2) or ''  # type: ignore
        if value is None or (isinstance(value, float) and math.isnan(value)): continue
        if not isinstance(value, (int, float)): continue
        rows.append({'grupo': group, 'parametro': name, 'valor': float(value),
                     'unidade': unit, 'serie': series.description})
    return rows


def load_annotations(exam: Exam, annos_root: str) -> dict:
    """Read the exam's annotations; build myocardium (lv_myo, rv_myo) from endo and epi
    contours when the export does not contain it (needed for mapping and LGE)."""
    from cardiometry.annotation import ImageAnnotation, make_myo
    folder = os.path.join(annos_root, exam.study_uid)
    annos = {}
    if not os.path.isdir(folder): return annos
    for name in os.listdir(folder):
        if not name.endswith('.json'): continue
        anno = ImageAnnotation.from_json(os.path.join(folder, name))
        for c in ('lv', 'rv', 'lv_lax', 'rv_lax'):
            if f'{c}_epi' in anno and f'{c}_myo' not in anno:
                anno[f'{c}_myo'] = make_myo(anno[f'{c}_epi'], anno.get(f'{c}_endo'))
        annos[name[:-5]] = anno
    return annos


def evaluate_exam(exam: Exam, annos_root: str, lge_methods: Sequence[str] = ('5SD', 'FWHM'),
                  hct: float | None = None, synthetic_hct: bool = False,
                  lge_auto_ref: bool = False) -> tuple[list[dict], list[str]]:
    """Run Cardiometry on all annotated series of one exam. Returns (rows, errors)."""
    from cardiometry.image import SAX, LAXMonoplane, LAXBiplane, MappingStack, LGEStack
    from cardiometry.result import Result

    annos = load_annotations(exam, annos_root)
    rows: list[dict] = []
    errors: list[str] = []
    by_kind: dict[str, list[Series]] = defaultdict(list)
    for s in exam.series.values():
        if s.kind: by_kind[s.kind].append(s)

    def attempt(what: str, fn):
        try:
            return fn()
        except Exception as e:
            errors.append(f'{what}: {type(e).__name__}: {e}')
            logger.debug(traceback.format_exc())
            return None

    for s in by_kind['sax']:
        sax = attempt(f'SAX {s.description}', lambda: SAX.from_paths(s.paths, annos))
        if sax is None: continue
        for ev, name in ((sax.LV, 'VE'), (sax.RV, 'VD')):
            res = attempt(f'{name} {s.description}', lambda: Result(ev))
            if res: rows += _rows_from_result(res, name, s)

    lax: dict[str, tuple[Series, object]] = {}
    for kind in ('lax2ch', 'lax4ch', 'lax3ch'):
        for s in by_kind[kind]:
            st = attempt(f'LAX {s.description}', lambda: LAXMonoplane.from_paths(s.paths, annos))
            if st is None: continue
            lax.setdefault(kind, (s, st))
            view = kind[3:].upper()
            for attr in ('LV', 'LA', 'RA', 'RV'):
                if kind == 'lax2ch' and attr in ('RA', 'RV'): continue
                ev = getattr(st, attr)
                res = attempt(f'{view} {attr}', lambda: Result(ev, prefix=f'{view} {attr}'))
                if res: rows += _rows_from_result(res, f'{view} {attr}', s)
    if 'lax2ch' in lax and 'lax4ch' in lax:
        bi = attempt('biplanar', lambda: LAXBiplane(lax['lax4ch'][1], lax['lax2ch'][1]))  # type: ignore
        if bi is not None:
            for attr in ('LV', 'LA'):
                ev = getattr(bi, attr)
                res = attempt(f'biplanar {attr}', lambda: Result(ev, prefix=f'Biplanar {attr}'))
                if res: rows += _rows_from_result(res, f'Biplanar {attr}', lax['lax4ch'][0])

    lax_ref = None
    if 'lax4ch' in lax:
        st = lax['lax4ch'][1]
        lax_ref = next((im for im in st.images if 'lv_lax_endo' in im.anno), None)  # type: ignore
    t1_stacks: dict[str, object] = {}
    for s in by_kind['mapping']:
        maps = attempt(f'mapa {s.description}',
                       lambda: MappingStack.from_paths(s.paths, annos, lax_ref=lax_ref))
        if maps is None and lax_ref is not None:
            maps = attempt(f'mapa {s.description} (sem referência LAX)',
                           lambda: MappingStack.from_paths(s.paths, annos))
        if maps is None: continue
        mod = maps.modality.value.replace('_POST', ' pós')
        if mod in ('T1', 'T1 pós'): t1_stacks.setdefault(mod, maps)
        g = attempt(f'{mod} global', lambda: maps.evaluation.Global())
        if g is not None and not g.is_nan:
            rows.append({'grupo': mod, 'parametro': f'{mod} global', 'valor': g.value,
                         'unidade': 'ms', 'serie': s.description})
            rows.append({'grupo': mod, 'parametro': f'{mod} global DP', 'valor': g.std,
                         'unidade': 'ms', 'serie': s.description})
        if any(im.position_value is None for im in maps.images):
            errors.append(f'{mod} AHA: sem posição dos cortes; contorne o VE no cine 4C '
                          '(lv_lax_endo) para calcular os segmentos')
            aha = None
        elif not all('sax_ref' in im.anno for im in maps.images):
            errors.append(f'{mod} AHA: falta o ponto de inserção do VD (sax_ref) nos mapas')
            aha = None
        else:
            aha = attempt(f'{mod} AHA', lambda: maps.evaluation.AHA())
        for seg, v in (aha or {}).items():
            if v.is_nan: continue
            rows.append({'grupo': mod, 'parametro': f'{mod} AHA {seg}', 'valor': v.value,
                         'unidade': 'ms', 'serie': s.description})

    if 'T1' in t1_stacks and 'T1 pós' in t1_stacks:
        ecv = attempt('ECV', lambda: ecv_global(t1_stacks['T1'], t1_stacks['T1 pós'], hct,
                                                 synthetic_hct))
        if ecv is not None:
            if ecv.get('erro'):
                errors.append(f"ECV: {ecv['erro']}")
            serie = 'T1 pré e pós'
            for k, unit in (('ECV', '%'), ('Hct', '%'), ('T1 sangue', 'ms'),
                            ('T1 pós sangue', 'ms')):
                if ecv.get(k) is not None and not math.isnan(ecv[k]):
                    rows.append({'grupo': 'ECV', 'parametro': k, 'valor': ecv[k], 'unidade': unit,
                                 'serie': serie + (f" (Hct {ecv['fonte']})" if k in ('ECV', 'Hct') else '')})

    for s in by_kind['lge']:
        lges = attempt(f'realce {s.description}', lambda: LGEStack.from_paths(s.paths, annos))
        if lges is None: continue
        need = {'myo_ref' for m in lge_methods if m.upper().endswith('SD')}
        need |= {'lge_ref' for m in lge_methods if m.upper() == 'FWHM'}
        missing = [im for im in lges.images if 'lv_myo' in im.anno
                   and any(k not in im.anno for k in need)]
        if missing and lge_auto_ref:
            n = sum(auto_lge_references(im) for im in missing)
            errors.append(f'realce: referência automática (remoto = setor de 60° mais escuro; '
                          f'FWHM = máximo no miocárdio) em {n} corte(s)')
        elif missing:
            errors.append(f'realce: {len(missing)} corte(s) sem região de referência '
                          f'({", ".join(sorted(need))}); use --realce-ref-auto ou desenhe as regiões')
        for method in lge_methods:
            r = attempt(f'realce {method}', lambda: lges.evaluation.enhancement(method))
            if r is None or r.percentage.is_nan: continue
            rows.append({'grupo': 'Realce', 'parametro': f'Realce {method}',
                         'valor': r.percentage.value, 'unidade': '%', 'serie': s.description})
            rows.append({'grupo': 'Realce', 'parametro': f'Realce {method} volume',
                         'valor': r.volume.value, 'unidade': 'ml', 'serie': s.description})

    for r in rows:
        r['exame'] = exam.label
        r['study_uid'] = exam.study_uid
    return rows, errors


# synthetic haematocrit (Treibel et al., JCMR 2016; Siemens 1.5 T MOLLI): Hct = a / T1blood[ms] + b
SYNTHETIC_HCT = (866.0, -0.1232)


def blood_pool_t1(stack, scale: float = 0.5) -> float:
    """Area-weighted mean T1 of the LV blood pool: the endocardial contour shrunk to
    `scale` of its size around its centroid, which keeps papillary muscles and partial
    volume at the border out."""
    from shapely.affinity import scale as shrink
    from cardiometry.utils.geometry import rasterize_weights
    total, weight = 0.0, 0.0
    for im in stack.images:
        if 'lv_endo' not in im.anno: continue
        endo = im.anno['lv_endo'].geom
        roi = shrink(endo, scale, scale, origin=endo.centroid)
        img = im.get_image()
        w = rasterize_weights(roi, img.shape)
        total += float((img * w).sum())
        weight += float(w.sum())
    return total / weight if weight else math.nan


def ecv_global(pre, post, hct: float | None = None, synthetic: bool = False) -> dict:
    """Global ECV (%) = (1 - Hct) x (1/T1myo_post - 1/T1myo_pre) / (1/T1blood_post - 1/T1blood_pre).
    Myocardial T1 uses Cardiometry's global value (same erosion as the maps); blood uses
    blood_pool_t1. hct as a fraction (0.42) or percentage (42)."""
    myo_pre, myo_post = pre.evaluation.Global().value, post.evaluation.Global().value
    b_pre, b_post = blood_pool_t1(pre), blood_pool_t1(post)
    out = {'T1 sangue': b_pre, 'T1 pós sangue': b_post, 'ECV': math.nan, 'Hct': math.nan}
    if hct is not None and not math.isnan(hct):
        h, out['fonte'] = (hct / 100 if hct > 1 else hct), 'laboratório'
    elif synthetic and b_pre > 0:
        a, b = SYNTHETIC_HCT
        h, out['fonte'] = a / b_pre + b, 'sintético'
    else:
        out['erro'] = 'sem hematócrito (use --hematocrito ou --hct-sintetico)'
        return out
    d_blood = 1 / b_post - 1 / b_pre
    if not d_blood or any(math.isnan(v) for v in (myo_pre, myo_post, d_blood)):
        out['erro'] = 'faltam contornos de miocárdio ou de cavidade nos mapas pré ou pós'
        return out
    out['Hct'] = h * 100
    out['ECV'] = (1 - h) * (1 / myo_post - 1 / myo_pre) / d_blood * 100
    return out


def auto_lge_references(im, sector_deg: float = 60) -> bool:
    """Reference regions for LGE when the reader did not draw them: remote myocardium
    (myo_ref, nSD method) = the darkest sector of the myocardium; enhancement reference
    (lge_ref, FWHM) = the whole myocardium, whose maximum is the brightest scar."""
    from shapely import Polygon
    from cardiometry.annotation import Annotation
    from cardiometry.utils.geometry import rasterize_weights
    myo = im.anno['lv_myo'].geom
    if myo.is_empty: return False
    img = im.get_image()
    c = myo.centroid
    r = max(myo.bounds[2] - myo.bounds[0], myo.bounds[3] - myo.bounds[1])
    best, best_mean = None, math.inf
    for start in range(0, 360, 15):
        angles = np.radians(np.linspace(start, start + sector_deg, 13))
        wedge = Polygon([(c.x, c.y)] + [(c.x + r * math.cos(a), c.y + r * math.sin(a))
                                        for a in angles])
        roi = myo.intersection(wedge)
        if roi.is_empty or roi.area < 4: continue
        w = rasterize_weights(roi, img.shape)
        if not w.sum(): continue
        mean = float((img * w).sum() / w.sum())
        if mean < best_mean: best, best_mean = roi, mean
    if best is None: return False
    if 'myo_ref' not in im.anno:
        im._anno['myo_ref'] = Annotation(best if best.geom_type == 'Polygon'
                                         else max(best.geoms, key=lambda g: g.area))
    if 'lge_ref' not in im.anno:
        im._anno['lge_ref'] = Annotation(myo)
    return True


COLUMNS = ['exame', 'grupo', 'parametro', 'valor', 'unidade', 'serie', 'study_uid']


def write_csv(rows: list[dict], path: str, columns: Sequence[str], br: bool = False) -> None:
    """br=True writes ';' separated values with decimal comma (Excel in Portuguese)."""
    with open(path, 'w', newline='', encoding='utf-8-sig' if br else 'utf-8') as f:
        w = csv.DictWriter(f, columns, delimiter=';' if br else ',', extrasaction='ignore')
        w.writeheader()
        for r in rows:
            if br:
                r = {k: (f'{v:.6g}'.replace('.', ',') if isinstance(v, float) else v)
                     for k, v in r.items()}
            w.writerow(r)


def read_table(path: str) -> list[dict]:
    """Read a long (exame, parametro, valor) or wide (exame + one column per parameter) table,
    comma or semicolon separated, decimal point or comma."""
    with open(path, encoding='utf-8-sig') as f:
        text = f.read()
    delim = ';' if text.splitlines()[0].count(';') > text.splitlines()[0].count(',') else ','
    rows = list(csv.DictReader(text.splitlines(), delimiter=delim))
    if not rows: return []

    def num(v: str | None) -> float | None:
        if v is None or not v.strip(): return None
        v = v.strip()
        if delim == ';': v = v.replace('.', '').replace(',', '.') if ',' in v else v
        try:
            return float(v)
        except ValueError:
            return None

    if 'parametro' in rows[0] and 'valor' in rows[0]:
        return [{'exame': r['exame'], 'parametro': r['parametro'], 'valor': x}
                for r in rows if (x := num(r['valor'])) is not None]
    out = []
    for r in rows:
        for k, v in r.items():
            if k == 'exame': continue
            if (x := num(v)) is not None:
                out.append({'exame': r['exame'], 'parametro': k, 'valor': x})
    return out


def read_hematocrit(path: str) -> dict[str, float]:
    """exame;hematocrito table (percentage or fraction, decimal comma accepted)"""
    out = {}
    for r in read_table(path):
        out[r['exame']] = r['valor']
    return out


def calculate(dicom_root: str, annos_root: str | None = None, out: str = 'resultados.csv',
              br: bool = False, lge_methods: Sequence[str] = ('5SD', 'FWHM'),
              hematocrit: dict[str, float] | None = None, synthetic_hct: bool = False,
              lge_auto_ref: bool = False) -> list[dict]:
    annos_root = annos_root or dicom_root
    hematocrit = hematocrit or {}
    exams = scan(dicom_root, annos_root)
    all_rows: list[dict] = []
    log: list[dict] = []
    for exam in exams:
        kinds = sorted({s.kind for s in exam.series.values() if s.kind})
        hct = hematocrit.get(exam.label, hematocrit.get(exam.study_uid))
        rows, errors = evaluate_exam(exam, annos_root, lge_methods, hct, synthetic_hct,
                                     lge_auto_ref)
        all_rows += rows
        print(f'{exam.label}: {len(rows)} medidas ({", ".join(kinds) or "nenhuma série contornada"})'
              + (f', {len(errors)} erro(s)' if errors else ''))
        log.append({'exame': exam.label, 'series': ', '.join(kinds), 'medidas': len(rows),
                    'erros': ' | '.join(errors)})
    write_csv(all_rows, out, COLUMNS, br)
    write_csv(log, os.path.splitext(out)[0] + '_log.csv',
              ['exame', 'series', 'medidas', 'erros'], br)
    return all_rows


# ---------------------------------------------------------------------------------------------
# step 2: comparison statistics
# ---------------------------------------------------------------------------------------------

def icc_3_1(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """ICC(3,1): two-way mixed effects, consistency, single measurement (Shrout & Fleiss),
    with 95% confidence interval. Returns (icc, lower, upper)."""
    x = np.column_stack([a, b]).astype(float)
    n, k = x.shape
    if n < 2: return (math.nan,) * 3
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_err = ((x - grand) ** 2).sum() - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    if ms_err == 0:
        return (1.0, 1.0, 1.0) if ms_rows > 0 else (math.nan,) * 3
    icc = (ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err)
    try:
        from scipy.stats import f as fdist
        F = ms_rows / ms_err
        df1, df2 = n - 1, (n - 1) * (k - 1)
        fl = F / fdist.ppf(0.975, df1, df2)
        fu = F * fdist.ppf(0.975, df2, df1)
        return icc, (fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1)
    except ImportError:
        return icc, math.nan, math.nan


def agreement(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    sd = d.std(ddof=1) if n > 1 else math.nan
    icc, lo, hi = icc_3_1(a, b)
    return {
        'n': n,
        'media_A': a.mean(), 'dp_A': a.std(ddof=1) if n > 1 else math.nan,
        'media_B': b.mean(), 'dp_B': b.std(ddof=1) if n > 1 else math.nan,
        'vies': d.mean(), 'dp_dif': sd,
        'lim_inf': d.mean() - 1.96 * sd, 'lim_sup': d.mean() + 1.96 * sd,
        'MAD': np.abs(d).mean(), 'MAD_dp': np.abs(d).std(ddof=1) if n > 1 else math.nan,
        'MAD_min': np.abs(d).min(), 'MAD_max': np.abs(d).max(),
        'vies_pct': (d / ((a + b) / 2)).mean() * 100 if np.all((a + b) != 0) else math.nan,
        'ICC': icc, 'ICC_IC95_inf': lo, 'ICC_IC95_sup': hi,
    }


def bland_altman_plot(a: Sequence[float], b: Sequence[float], title: str, path: str,
                      label_a: str = 'A', label_b: str = 'B', unit: str = '') -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a, b = np.asarray(a, float), np.asarray(b, float)
    mean, d = (a + b) / 2, a - b
    bias, sd = d.mean(), d.std(ddof=1) if len(d) > 1 else 0.0
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    ax.scatter(mean, d, s=14, color='#1f4e79', alpha=0.8)
    for y, ls in ((bias, '-'), (bias + 1.96 * sd, '--'), (bias - 1.96 * sd, '--')):
        ax.axhline(y, color='#c00000', ls=ls, lw=1)
        ax.annotate(f'{y:.2f}', xy=(1, y), xycoords=('axes fraction', 'data'),
                    xytext=(3, 0), textcoords='offset points', va='center', fontsize=7,
                    color='#c00000')
    u = f' [{unit}]' if unit else ''
    ax.set_xlabel(f'Média ({label_a} + {label_b}) / 2{u}')
    ax.set_ylabel(f'Diferença ({label_a} − {label_b}){u}')
    ax.set_title(title, fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


STAT_COLUMNS = ['parametro', 'unidade', 'n', 'media_A', 'dp_A', 'media_B', 'dp_B', 'vies',
                'dp_dif', 'lim_inf', 'lim_sup', 'vies_pct', 'MAD', 'MAD_dp', 'MAD_min',
                'MAD_max', 'ICC', 'ICC_IC95_inf', 'ICC_IC95_sup']


def compare(path_a: str, path_b: str, out_dir: str = 'comparacao', label_a: str = 'Cardiometry',
            label_b: str = 'Referência', br: bool = False, plots: bool = True,
            min_n: int = 3) -> list[dict]:
    a, b = read_table(path_a), read_table(path_b)
    units = {}
    with open(path_a, encoding='utf-8-sig') as f:
        first = f.readline()
    if 'unidade' in first:
        for r in csv.DictReader(open(path_a, encoding='utf-8-sig'),
                                delimiter=';' if first.count(';') > first.count(',') else ','):
            units[r['parametro']] = r.get('unidade', '')
    va = {(r['exame'], r['parametro']): r['valor'] for r in a}
    vb = {(r['exame'], r['parametro']): r['valor'] for r in b}
    params = sorted({p for _, p in va} & {p for _, p in vb})
    os.makedirs(out_dir, exist_ok=True)
    stats, pairs_rows = [], []
    for p in params:
        exams = sorted({e for e, q in va if q == p} & {e for e, q in vb if q == p})
        if len(exams) < min_n: continue
        xa = [va[(e, p)] for e in exams]
        xb = [vb[(e, p)] for e in exams]
        s = {'parametro': p, 'unidade': units.get(p, '')} | agreement(xa, xb)
        stats.append(s)
        pairs_rows += [{'exame': e, 'parametro': p, label_a: x, label_b: y, 'diferenca': x - y}
                       for e, x, y in zip(exams, xa, xb)]
        if plots:
            fname = re.sub(r'[^\w.-]+', '_', p).strip('_') + '.png'
            bland_altman_plot(xa, xb, p, os.path.join(out_dir, fname), label_a, label_b,
                              units.get(p, ''))
    write_csv(stats, os.path.join(out_dir, 'estatisticas.csv'), STAT_COLUMNS, br)
    write_csv(pairs_rows, os.path.join(out_dir, 'pares.csv'),
              ['exame', 'parametro', label_a, label_b, 'diferenca'], br)
    only_a = sorted({p for _, p in va} - {p for _, p in vb})
    only_b = sorted({p for _, p in vb} - {p for _, p in va})
    if only_b:
        print(f'Parâmetros só na referência (nomes diferentes?): {", ".join(only_b[:15])}')
    print(f'{len(stats)} parâmetros comparados; {len(only_a)} só no {label_a}. '
          f'Resultados em {out_dir}/')
    return stats


def template(results_path: str, out: str, br: bool = False) -> None:
    """Write an empty reference table (one row per exam, one column per parameter)."""
    rows = read_table(results_path)
    params = list(dict.fromkeys(r['parametro'] for r in rows))
    exams = list(dict.fromkeys(r['exame'] for r in rows))
    write_csv([{'exame': e} for e in exams], out, ['exame'] + params, br)


# ---------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------

def main(argv: Iterable[str] | None = None) -> None:
    import argparse
    p = argparse.ArgumentParser(
        prog='cardiometry-estudo',
        description='Cardiometry em lote para estudos de validação')
    sub = p.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('calcular', help='roda o Cardiometry em todos os exames de uma pasta')
    c.add_argument('dicom', help='pasta com os DICOMs (um exame por subpasta ou tudo junto)')
    c.add_argument('-c', '--contornos', help='pasta dos contornos <Study>/<SOP>.json '
                   '(padrão: a própria pasta dos DICOMs)')
    c.add_argument('-o', '--saida', default='resultados.csv')
    c.add_argument('--realce', default='5SD,FWHM',
                   help='métodos de realce, separados por vírgula (ex.: 5SD,6SD,FWHM)')
    c.add_argument('--excel-br', action='store_true',
                   help='CSV com ";" e vírgula decimal (Excel em português)')
    c.add_argument('--hematocrito', help='tabela exame;hematocrito (%%) para o ECV')
    c.add_argument('--hct-sintetico', action='store_true',
                   help='sem hematócrito do laboratório, usa o sintético pelo T1 do sangue '
                        '(Treibel 2016, Siemens 1,5 T MOLLI)')
    c.add_argument('--realce-ref-auto', action='store_true',
                   help='cria as regiões de referência do realce quando não foram desenhadas')

    m = sub.add_parser('modelo', help='gera uma planilha de referência vazia para preencher')
    m.add_argument('resultados')
    m.add_argument('-o', '--saida', default='referencia.csv')
    m.add_argument('--excel-br', action='store_true')

    k = sub.add_parser('comparar', help='Bland-Altman, MAD e ICC(3,1) contra uma referência')
    k.add_argument('resultados', help='tabela do Cardiometry (saída de "calcular")')
    k.add_argument('referencia', help='tabela de referência (longa ou uma coluna por parâmetro)')
    k.add_argument('-o', '--saida', default='comparacao')
    k.add_argument('--nome-a', default='Cardiometry')
    k.add_argument('--nome-b', default='Referência')
    k.add_argument('--min-n', type=int, default=3)
    k.add_argument('--sem-graficos', action='store_true')
    k.add_argument('--excel-br', action='store_true')

    args = p.parse_args(list(argv) if argv is not None else None)
    if args.cmd == 'calcular':
        calculate(args.dicom, args.contornos, args.saida, args.excel_br,
                  [x.strip() for x in args.realce.split(',') if x.strip()],
                  read_hematocrit(args.hematocrito) if args.hematocrito else None,
                  args.hct_sintetico, args.realce_ref_auto)
    elif args.cmd == 'modelo':
        template(args.resultados, args.saida, args.excel_br)
    else:
        compare(args.resultados, args.referencia, args.saida, args.nome_a, args.nome_b,
                args.excel_br, not args.sem_graficos, args.min_n)


if __name__ == '__main__':
    main()
