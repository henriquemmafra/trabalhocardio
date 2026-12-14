import math
import os
import pytest
from shapely import Polygon, LineString, Point, MultiPoint, MultiPolygon
from cardiometry.annotation import ImageAnnotation, LAXAnnotation
from cardiometry.io.cvi42 import parse_cvi42_xml, read_cvi42_xml

SUB = 8  # subpixel resolution used in the fixture


def _circle(cx, cy, r, n=64):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
            for i in range(n)]


def _contour_xml(name, points):
    pts = ''.join(
        f'<Hash:item><Point:x>{round(x * SUB)}</Point:x><Point:y>{round(y * SUB)}</Point:y></Hash:item>'
        for x, y in points)
    return (f'<Hash:item Hash:key="{name}"><List:item Hash:key="Points">{pts}</List:item>'
            f'<Hash:item Hash:key="SubpixelResolution">{SUB}</Hash:item></Hash:item>')


def _write_xml(path, images):
    body = ''
    for uid, contours in images.items():
        cs = ''.join(_contour_xml(n, p) for n, p in contours.items())
        body += f'<Hash:item Hash:key="{uid}"><Hash:item Hash:key="Contours">{cs}</Hash:item></Hash:item>'
    xml = ('<?xml version="1.0"?><Hash:root xmlns:Hash="h" xmlns:List="l" xmlns:Point="p">'
           f'<Hash:item Hash:key="ImageStates">{body}</Hash:item></Hash:root>')
    path.write_text(xml)


@pytest.fixture
def xml(tmp_path):
    p = tmp_path / 'study.xml'
    _write_xml(p, {
        '1.2.3.1': {
            'saendocardialContour': _circle(50, 50, 10),
            'saepicardialContour': _circle(50, 50, 15),
            'sarvepicardialContour': _circle(30, 50, 12)[:30],
            'sacardialRefPointContour': [(38, 40)],
            'saPapMusclesContour': _circle(52, 52, 2),
            'unknownContour': _circle(10, 10, 3),
        },
        '1.2.3.2': {
            'laxLaContour': _circle(50, 30, 15)[:40],
            'laxLaExtentPoints': [(40, 40), (60, 40), (50, 10)],
        },
    })
    return str(p)


def test_parse_applies_subpixel_resolution(xml):
    raw = parse_cvi42_xml(xml)
    assert set(raw) == {'1.2.3.1', '1.2.3.2'}
    x, y = raw['1.2.3.1']['saendocardialContour'][0]
    assert x == pytest.approx(60, abs=1 / SUB) and y == pytest.approx(50, abs=1 / SUB)


def test_geometry_types(xml):
    annos = read_cvi42_xml(xml)
    sax, lax = annos['1.2.3.1'], annos['1.2.3.2']
    assert isinstance(sax['lv_endo'].geom, Polygon)
    assert sax['lv_endo'].geom.area == pytest.approx(math.pi * 100, rel=0.01)
    assert isinstance(sax['rv_epi'].geom, LineString)
    assert isinstance(sax['sax_ref'].geom, Point)
    assert isinstance(sax['lv_myo'].geom, Polygon)  # created from endo + epi
    assert sax['lv_myo'].geom.area == pytest.approx(math.pi * (225 - 100), rel=0.01)
    assert 'unknownContour' not in sax
    assert isinstance(lax['la'], LAXAnnotation) and isinstance(lax['la'].geom, LineString)
    assert isinstance(lax['la_extent'].geom, MultiPoint)


def test_multiple_papillary_contours_merge():
    from cardiometry.annotation import Annotation
    from cardiometry.io.cvi42 import _merge
    merged = _merge(Annotation(Polygon(_circle(5, 5, 2))), Polygon(_circle(20, 20, 2)))
    assert isinstance(merged.geom, MultiPolygon) and len(merged.geom.geoms) == 2


def test_json_roundtrip(xml, tmp_path):
    anno = read_cvi42_xml(xml)['1.2.3.1']
    out = tmp_path / 'a.json'
    anno.to_json(str(out))
    back = ImageAnnotation.from_json(str(out))
    assert back['lv_endo'].geom.equals(anno['lv_endo'].geom)
