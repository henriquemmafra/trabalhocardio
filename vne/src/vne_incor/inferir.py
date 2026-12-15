"""Gera o VNE de um exame DICOM e grava como série DICOM (mesmo estudo, nova série)."""
from __future__ import annotations

import datetime
import os

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from . import normalizar
from .onnx_io import ModeloONNX
from .parear import parear_exame

DESCRICAO = "VNE pesquisa - NAO DIAGNOSTICO"


def _dicom_vne(img: np.ndarray, trio: dict, ref_path: str, serie_uid: str, num: int, arq: str):
    ref = pydicom.dcmread(ref_path, stop_before_pixels=True)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(arq, {}, file_meta=meta, preamble=b"\0" * 128)
    for tag in ("PatientName", "PatientID", "PatientBirthDate", "PatientSex", "StudyInstanceUID",
                "StudyDate", "StudyTime", "StudyID", "AccessionNumber", "FrameOfReferenceUID",
                "ReferringPhysicianName", "SliceThickness"):
        if tag in ref:
            setattr(ds, tag, ref.get(tag))
    ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.SeriesInstanceUID = serie_uid
    ds.SeriesNumber = 900 + int(ref.get("SeriesNumber", 0) or 0) % 100
    ds.SeriesDescription = DESCRICAO
    ds.ImageType = ["DERIVED", "SECONDARY", "VNE"]
    ds.InstanceNumber = num
    ds.ContentDate = datetime.date.today().strftime("%Y%m%d")
    g = trio
    ds.ImagePositionPatient = [float(v) for v in g["grade_origem"]]
    ds.ImageOrientationPatient = [float(v) for v in np.concatenate([g["grade_linha"], g["grade_coluna"]])]
    ds.PixelSpacing = [float(g["grade_mm"])] * 2
    ds.Rows, ds.Columns = img.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    px = np.clip((img + 0.2) * 1000, 0, 65535).astype(np.uint16)  # 0 = -0.2 na escala do alvo
    ds.RescaleSlope, ds.RescaleIntercept = 1, 0
    ds.WindowCenter, ds.WindowWidth = 700, 1400
    ds.PixelData = px.tobytes()
    ds.save_as(arq, enforce_file_format=True)


def inferir_exame(pasta: str, modelo: str, saida: str, figura: bool = True, log=print) -> list[str]:
    os.makedirs(saida, exist_ok=True)
    m = ModeloONNX(modelo)
    trios = parear_exame(pasta, exigir_lge=False, log=log)
    serie_uid = generate_uid()
    arqs = []
    for k, t in enumerate(trios):
        cine, ir, t1 = normalizar.entradas(t)
        vne = m(cine, ir, t1) * t["mascara"]
        arq = os.path.join(saida, f"VNE_{k + 1:02d}.dcm")
        _dicom_vne(vne, t, t["_info"]["t1_ref"].caminho, serie_uid, k + 1, arq)
        arqs.append(arq)
        if figura:
            painel(t, vne, os.path.join(saida, f"VNE_{k + 1:02d}.png"))
        log(f"  {arq}")
    return arqs


def painel(trio: dict, vne: np.ndarray, arq: str):
    """PNG lado a lado: T1 nativo | VNE | LGE real (se houver)."""
    from PIL import Image

    def u8(a, lo=None, hi=None):
        lo = np.percentile(a, 1) if lo is None else lo
        hi = np.percentile(a, 99.5) if hi is None else hi
        return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)

    cols = [u8(trio["t1"], 0, 2000), u8(vne, -0.1, 1.2)]
    if "lge" in trio:
        cols.append(u8(normalizar.alvo(trio)[0], -0.1, 1.2))
    Image.fromarray(np.concatenate(cols, 1)).resize((256 * len(cols), 256)).save(arq)
