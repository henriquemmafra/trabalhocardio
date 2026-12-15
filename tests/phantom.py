"""Synthetic DICOM exam (phantom) with known geometry for tests."""
import json
import math
import os

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

PIXEL = 1.5      # mm
THICK = 8.0      # mm, contiguous slices
N = 96           # matrix


def circle(cx, cy, r, n=90):
    return [[cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)]
            for i in range(n + 1)]


def poly(coords, holes=()):
    return {'type': 'Polygon', 'coordinates': [coords, *holes]}


def write_dicom(path, study, series, desc, img, z, trigger=0.0, number=1, image_type=None,
                orientation=(1, 0, 0, 0, 1, 0), position=None):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    sop = generate_uid()
    meta.MediaStorageSOPInstanceUID = sop
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = sop
    ds.StudyInstanceUID = study
    ds.SeriesInstanceUID = series
    ds.Modality = 'MR'
    ds.PatientName = 'PHANTOM'
    ds.PatientID = 'PHANTOM'
    ds.PatientSize = 1.75
    ds.PatientWeight = 75
    ds.SeriesDescription = desc
    ds.SeriesNumber = 1
    ds.InstanceNumber = number
    ds.ImageType = image_type or ['ORIGINAL', 'PRIMARY', 'M']
    ds.ImageOrientationPatient = list(orientation)
    ds.ImagePositionPatient = list(position) if position else [0, 0, z]
    ds.SliceLocation = z
    ds.PixelSpacing = [PIXEL, PIXEL]
    ds.SliceThickness = THICK
    ds.SpacingBetweenSlices = THICK
    ds.TriggerTime = trigger
    ds.NominalInterval = 800
    ds.Rows, ds.Columns = img.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = 'MONOCHROME2'
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleIntercept = 0
    ds.RescaleSlope = 1
    ds.PixelData = img.astype(np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return sop


def line(points):
    return {'type': 'LineString', 'coordinates': points}


def lax_u(c, half_width, z_base, z_tip, z0, n=40):
    """open U-shaped contour in a long-axis image (pixel coordinates, rows along +z)"""
    pts = []
    for i in range(n + 1):
        t = math.pi * i / n
        x = c - half_width * math.cos(t)
        z = z_base + (z_tip - z_base) * math.sin(t)
        pts.append([x, (z - z0) / PIXEL])
    return pts


def make_exam(root, annos, rng=None, lax=False):
    """Write one exam. Returns the expected values."""
    rng = rng or np.random.default_rng(0)
    study = generate_uid()
    os.makedirs(os.path.join(root, 'exame01'), exist_ok=True)
    os.makedirs(os.path.join(annos, study), exist_ok=True)

    def save_anno(sop, d):
        with open(os.path.join(annos, study, f'{sop}.json'), 'w') as f:
            json.dump(d, f)

    c = N / 2
    # cine short axis: 4 slices x 2 phases, ED endo r=20 px, ES endo r=15 px, epi r=26 px
    sax = generate_uid()
    k = 0
    for s in range(4):
        for p, (r_endo, r_epi) in enumerate([(20, 26), (15, 24)]):
            k += 1
            img = np.full((N, N), 100) + rng.integers(0, 5, (N, N))
            sop = write_dicom(os.path.join(root, 'exame01', f'sax{k:03d}.dcm'), study, sax,
                              'CINE_SA_Lfov', img, z=s * THICK, trigger=p * 300.0, number=k)
            save_anno(sop, {'lv_endo': {'geom': poly(circle(c, c, r_endo))},
                            'lv_epi': {'geom': poly(circle(c, c, r_epi))}})

    # native T1 map, 2 slices, myocardium 1000 ms
    t1 = generate_uid()
    for s in range(2):
        img = np.zeros((N, N))
        yy, xx = np.mgrid[:N, :N]
        rr = np.hypot(xx + .5 - c, yy + .5 - c)
        img[(rr > 18) & (rr < 28)] = 1000
        img[rr <= 18] = 1600
        sop = write_dicom(os.path.join(root, 'exame01', f't1_{s}.dcm'), study, t1,
                          'MAPA T1 SA PRE (medio e basal)_MOCO_T1', img, z=10 + s * 20,
                          number=s + 1, image_type=['DERIVED', 'PRIMARY', 'T1 MAP', 'T1'])
        save_anno(sop, {'lv_endo': {'geom': poly(circle(c, c, 20))},
                        'lv_epi': {'geom': poly(circle(c, c, 26))},
                        'sax_ref': {'geom': {'type': 'Point', 'coordinates': [c - 18, c - 18]}}})

    # post-contrast T1 map, Portuguese description
    t1p = generate_uid()
    yy, xx = np.mgrid[:N, :N]
    rr = np.hypot(xx + .5 - c, yy + .5 - c)
    img = np.full((N, N), 450.0); img[rr <= 18] = 300
    sop = write_dicom(os.path.join(root, 'exame01', 't1pos.dcm'), study, t1p,
                      'MAPA T1 SA POS GD >700_MOCO_T1', img, z=10,
                      image_type=['DERIVED', 'PRIMARY', 'T1 MAP', 'T1'])
    save_anno(sop, {'lv_endo': {'geom': poly(circle(c, c, 20))},
                    'lv_epi': {'geom': poly(circle(c, c, 26))}})

    # LGE: remote myocardium ~100, a bright block in the lateral wall
    lge = generate_uid()
    for s in range(3):
        img = 100 + rng.normal(0, 3, (N, N))
        img[30:66, 70:80] = 900  # crosses the lateral wall (x from 70 to 74 is myocardium)
        sop = write_dicom(os.path.join(root, 'exame01', f'lge_{s}.dcm'), study, lge,
                          'PSIR SA HR_PSIR', np.clip(img, 0, None), z=s * THICK, number=s + 1)
        save_anno(sop, {'lv_endo': {'geom': poly(circle(c, c, 20))},
                        'lv_epi': {'geom': poly(circle(c, c, 26))},
                        'myo_ref': {'geom': poly(circle(c - 23, c, 2.5))}})
    if lax:
        # 4CH (x-z plane) and 2CH (y-z plane) cines; LV from base z=-4 to apex, LA above base
        z0 = -24.0
        views = {'CINE_4CH_Lfov': ((1, 0, 0, 0, 0, 1), (0, c * PIXEL, z0)),
                 'CINE_2CH_Lfov': ((0, 1, 0, 0, 0, 1), (c * PIXEL, 0, z0))}
        for desc, (ori, pos) in views.items():
            ser = generate_uid()
            for p, (r_lv, apex, r_la, top) in enumerate([(20, 36, 12, -16), (15, 32, 15, -20)]):
                img = np.full((N, N), 100)
                sop = write_dicom(os.path.join(root, 'exame01', f'{desc}_{p}.dcm'), study, ser,
                                  desc, img, z=0, trigger=p * 300.0, number=p + 1,
                                  orientation=ori, position=pos)
                save_anno(sop, {
                    'lv_lax_endo': {'geom': line(lax_u(c, r_lv, -4, apex, z0)),
                                    'valve_tip': {'type': 'Point', 'coordinates': []}},
                    'la': {'geom': line(lax_u(c, r_la, -4, top, z0)),
                           'valve_tip': {'type': 'Point', 'coordinates': []}},
                })
    return {'study': study, 'EF': (1 - 15 ** 2 / 20 ** 2) * 100}
