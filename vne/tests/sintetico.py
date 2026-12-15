"""Exame sintético em DICOM (sem dados de paciente) para os testes."""
from __future__ import annotations

import os

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

LINHA = np.array([1.0, 0.0, 0.0])
COLUNA = np.array([0.0, 1.0, 0.0])
ALVO = np.array([12.0, -8.0, 0.0])  # ponto 3D marcado com um disco claro em todas as séries


def _img(rows, cols, mm, ipp, t=0.0):
    i, j = np.mgrid[0:rows, 0:cols]
    x = ipp[0] + j * mm
    y = ipp[1] + i * mm
    r = np.hypot(x - ALVO[0], y - ALVO[1])
    pulsa = 1 + 0.3 * np.sin(2 * np.pi * t)
    a = 200 + 1500 * (r < 6) + 600 * ((r > 18 * pulsa) & (r < 30 * pulsa))
    return a.astype(np.uint16)


def _salvar(pasta, serie, desc, n, pix, ipp, mm, z, tipo, hora, ti=None, trig=None, estudo=None, foruid=None):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("x", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
    ds.PatientName, ds.PatientID, ds.PatientBirthDate = "Fulano^Teste", "123456", "19700101"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = estudo, serie, foruid
    ds.SeriesNumber, ds.SeriesDescription, ds.InstanceNumber = abs(hash(serie)) % 90 + 1, desc, n
    ds.Modality, ds.ImageType = "MR", tipo
    ds.ImagePositionPatient = [float(ipp[0]), float(ipp[1]), float(z)]
    ds.ImageOrientationPatient = [*LINHA, *COLUNA]
    ds.PixelSpacing = [mm, mm]
    ds.SliceThickness = 8
    ds.AcquisitionTime = hora
    if ti is not None:
        ds.InversionTime = ti
    if trig is not None:
        ds.TriggerTime = trig
    ds.Rows, ds.Columns = pix.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = pix.tobytes()
    os.makedirs(pasta, exist_ok=True)
    ds.save_as(os.path.join(pasta, f"{serie[-8:]}_{n:03d}.dcm"), enforce_file_format=True)


def criar_exame(pasta: str, com_psir=True, z=0.0):
    est, fo = generate_uid(), generate_uid()
    # cine: 15 fases, 1,2 mm, FOV deslocado
    s = generate_uid()
    for k in range(15):
        _salvar(pasta, s, "CINE_SA_Lfov", k + 1, _img(220, 200, 1.2, (-130, -120), k / 15), (-130, -120), 1.2,
                z + 1.0, ["ORIGINAL", "PRIMARY", "M", "RETRO"], "100000", trig=k * 50.0, estudo=est, foruid=fo)
    # MOLLI MOCO: 8 TIs, 1,6 mm
    s = generate_uid()
    for k, ti in enumerate([120, 200, 1000, 1100, 1900, 2000, 2800, 3700]):
        _salvar(pasta, s, "MAPA T1 SA PRE_MOCO", k + 1, _img(190, 160, 1.6, (-140, -150)), (-140, -150), 1.6, z,
                ["ORIGINAL", "PRIMARY", "M", "MOCO"], "100500", ti=ti, estudo=est, foruid=fo)
    # mapa T1
    _salvar(pasta, generate_uid(), "MAPA T1 SA PRE_MOCO_T1", 1, _img(190, 160, 1.6, (-140, -150)), (-140, -150),
            1.6, z, ["DERIVED", "PRIMARY", "T1 MAP", "MOCO"], "100501", estudo=est, foruid=fo)
    # mapa T1 pós (deve ser ignorado)
    _salvar(pasta, generate_uid(), "MAPA T1 SA POS GD_MOCO_T1", 1, _img(190, 160, 1.6, (-140, -150)),
            (-140, -150), 1.6, z, ["DERIVED", "PRIMARY", "T1 MAP", "MOCO"], "103500", estudo=est, foruid=fo)
    if com_psir:
        _salvar(pasta, generate_uid(), "PSIR SA HR_PSIR", 1, _img(300, 300, 0.8, (-120, -120)), (-120, -120), 0.8,
                z + 2.0, ["ORIGINAL", "PRIMARY", "R", "DIS2D"], "102000", estudo=est, foruid=fo)
    return pasta
