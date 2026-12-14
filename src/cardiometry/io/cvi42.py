"""Import contours exported from cvi42 (Circle Cardiovascular Imaging) as XML.

cvi42 can export the contours of a study as an XML file ("Export contours").
In that file each annotated DICOM image is identified by its SOPInstanceUID
and holds a list of named contours with point coordinates in pixel units,
scaled by an integer subpixel resolution.

This module converts such a file into Cardiometry annotations:

    from cardiometry.io.cvi42 import read_cvi42_xml, write_annotations
    annos = read_cvi42_xml('study.xml')              # dict[SOPInstanceUID, ImageAnnotation]
    sax = SAX.from_paths(dicom_paths, annos)         # use directly ...
    write_annotations(annos, 'annos', dicom_paths)   # ... or save as annos/StudyUID/SOP.json

The mapping from cvi42 contour names to Cardiometry annotation keys is kept in
CVI42_NAME_MAP and can be overridden with the ``name_map`` argument. Names that
are not mapped are reported once in the log and skipped.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from typing import get_args, get_origin, get_type_hints
from xml.dom import minidom

import pydicom
from shapely import LineString, MultiPoint, MultiPolygon, Point, Polygon

from cardiometry import logger
from cardiometry.annotation import Annotation, Annotations, ImageAnnotation, LAXAnnotation

# cvi42 contour name -> Cardiometry annotation key.
# Names marked "verify" have not yet been confirmed against a real cvi42 export.
CVI42_NAME_MAP: dict[str, str] = {
    # short axis
    'saendocardialContour': 'lv_endo',
    'saepicardialContour': 'lv_epi',
    'sarvendocardialContour': 'rv_endo',
    'sarvepicardialContour': 'rv_epi',
    'saPapMusclesContour': 'lv_pamu',                  # verify
    'sarvPapMusclesContour': 'rv_pamu',                # verify
    'sacardialRefPointContour': 'sax_ref',             # RV insertion point
    # tissue characterisation (mapping / LGE)
    'saReferenceMyoContour': 'myo_ref',                # remote myocardium (nSD), verify
    'saEnhancementReferenceMyoContour': 'lge_ref',     # enhanced reference (FWHM), verify
    'excludeEnhancementAreaContour': 'lge_ex',         # verify
    'noReflowAreaContour': 'lge_ex',                   # verify
    # long axis
    'laxLvEndocardialContour': 'lv_lax_endo',
    'laxLvEpicardialContour': 'lv_lax_epi',
    'laxRvEndocardialContour': 'rv_lax_endo',
    'laxRvEpicardialContour': 'rv_lax_epi',
    'laxLaContour': 'la',
    'laxRaContour': 'ra',
    'laxLvExtentPoints': 'lv_extent',
    'laxRvExtentPoints': 'rv_extent',
    'laxLaExtentPoints': 'la_extent',
    'laxRaExtentPoints': 'ra_extent',
}

_HINTS = get_type_hints(Annotations)


def _elements(node) -> list:
    return [c for c in node.childNodes if c.nodeType == c.ELEMENT_NODE]


def _parse_contour(node) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    sub = 1
    for child in _elements(node):
        key = child.getAttribute('Hash:key')
        if key == 'Points':
            for p in _elements(child):
                x = float(p.getElementsByTagName('Point:x')[0].firstChild.data)
                y = float(p.getElementsByTagName('Point:y')[0].firstChild.data)
                points.append((x, y))
        elif key == 'SubpixelResolution':
            sub = int(child.firstChild.data)
    return [(x / sub, y / sub) for x, y in points]


def parse_cvi42_xml(path: str) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """Return raw contours as {SOPInstanceUID: {cvi42 contour name: [(x, y), ...]}}."""
    dom = minidom.parse(path)
    result: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for node in dom.getElementsByTagName('*'):
        if node.getAttribute('Hash:key') != 'ImageStates':
            continue
        for image in _elements(node):
            uid = image.getAttribute('Hash:key')
            for item in _elements(image):
                if item.getAttribute('Hash:key') != 'Contours':
                    continue
                contours = {c.getAttribute('Hash:key'): _parse_contour(c) for c in _elements(item)}
                contours = {k: v for k, v in contours.items() if v}
                if contours:
                    result.setdefault(uid, {}).update(contours)
    return result


def _allowed(key: str) -> tuple[type, ...]:
    hint = _HINTS[key]
    if get_origin(hint) is None:  # LAXAnnotation
        return (LineString,)
    args = get_args(get_args(hint)[0]) or get_args(hint)
    return tuple(a for a in args if isinstance(a, type))


def to_geometry(key: str, points: list[tuple[float, float]]):
    """Build the shapely geometry Cardiometry expects for an annotation key."""
    allowed = _allowed(key)
    if Polygon in allowed:
        if len(points) < 3:
            raise ValueError(f'{key}: polygon needs at least 3 points, got {len(points)}')
        return Polygon(points)
    if LineString in allowed:
        return LineString(points)
    if Point in allowed:
        return Point(points[0])
    if MultiPoint in allowed:
        return MultiPoint(points)
    raise ValueError(f'{key}: unsupported geometry types {allowed}')


def _merge(existing: Annotation, new_geom) -> Annotation:
    """Combine several cvi42 contours that map to one key (e.g. papillary muscles)."""
    old = existing.geom
    polys = list(old.geoms) if isinstance(old, MultiPolygon) else [old]
    if not isinstance(new_geom, Polygon) or not all(isinstance(p, Polygon) for p in polys):
        raise ValueError('only polygon annotations can be merged')
    return Annotation(MultiPolygon(polys + [new_geom]))


def to_image_annotation(
    contours: dict[str, list[tuple[float, float]]],
    name_map: dict[str, str] | None = None,
    offset: float = 0.0,
    unmapped: set[str] | None = None,
) -> ImageAnnotation:
    """Convert the contours of one image into an ImageAnnotation.

    offset is added to all coordinates, for the case that cvi42 and Cardiometry
    use different pixel origins (pixel corner vs. pixel centre).
    """
    name_map = CVI42_NAME_MAP if name_map is None else name_map
    anno = ImageAnnotation()
    for name, points in contours.items():
        key = name_map.get(name)
        if key is None:
            if unmapped is not None: unmapped.add(name)
            continue
        points = [(x + offset, y + offset) for x, y in points]
        geom = to_geometry(key, points)
        if key in anno and Polygon in _allowed(key) and MultiPolygon in _allowed(key):
            anno[key] = _merge(anno[key], geom)
            continue
        if key in anno:
            logger.warning(f'{name}: duplicate contour for {key}, keeping the first')
            continue
        anno[key] = LAXAnnotation(geom) if get_origin(_HINTS[key]) is None \
            else Annotation(geom)
    for key in [k for k, v in anno.items() if not v.geom.is_valid]:
        anno[key] = anno[key].fix_invalid(allow_multi=MultiPolygon in _allowed(key))
    if any(k in anno for k in ('lv_epi', 'rv_epi', 'lv_lax_epi', 'rv_lax_epi')):
        anno.add_myo()
    return anno


def read_cvi42_xml(
    path: str, name_map: dict[str, str] | None = None, offset: float = 0.0
) -> dict[str, ImageAnnotation]:
    """Read a cvi42 contour XML export into {SOPInstanceUID: ImageAnnotation}."""
    unmapped: set[str] = set()
    annos = {uid: to_image_annotation(c, name_map, offset, unmapped)
             for uid, c in parse_cvi42_xml(path).items()}
    if unmapped:
        logger.warning(f'cvi42 contours without mapping were skipped: {sorted(unmapped)}')
    return {uid: a for uid, a in annos.items() if len(a)}


def write_annotations(
    annos: dict[str, ImageAnnotation], out_dir: str, dicom_paths: Iterable[str]
) -> int:
    """Save annotations as out_dir/StudyInstanceUID/SOPInstanceUID.json.

    The StudyInstanceUID is read from the DICOM headers in dicom_paths.
    Returns the number of files written.
    """
    n = 0
    for path in dicom_paths:
        ds = pydicom.dcmread(path, stop_before_pixels=True,
                             specific_tags=['StudyInstanceUID', 'SOPInstanceUID'])
        sop = str(ds.SOPInstanceUID)
        if sop not in annos: continue
        folder = os.path.join(out_dir, str(ds.StudyInstanceUID))
        os.makedirs(folder, exist_ok=True)
        annos[sop].to_json(os.path.join(folder, f'{sop}.json'))
        n += 1
    missing = len(annos) - n
    if missing > 0:
        logger.warning(f'{missing} annotated images were not found among the DICOM files')
    return n


def main(argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description='Convert a cvi42 contour XML export to Cardiometry JSON annotations')
    parser.add_argument('xml', help='cvi42 contour export (.xml)')
    parser.add_argument('dicom_dir', help='folder with the DICOM files of the study')
    parser.add_argument('out_dir', help='output folder for annotations')
    parser.add_argument('--offset', type=float, default=0.0,
                        help='pixel offset added to all coordinates (default 0)')
    args = parser.parse_args(argv)
    paths = [os.path.join(r, f) for r, _, fs in os.walk(args.dicom_dir) for f in fs]
    annos = read_cvi42_xml(args.xml, offset=args.offset)
    dicoms = []
    for p in paths:
        try:
            pydicom.dcmread(p, stop_before_pixels=True, specific_tags=['SOPInstanceUID'])
            dicoms.append(p)
        except Exception:
            continue
    n = write_annotations(annos, args.out_dir, dicoms)
    print(f'{n} annotation files written to {args.out_dir}')


if __name__ == '__main__':
    main()
