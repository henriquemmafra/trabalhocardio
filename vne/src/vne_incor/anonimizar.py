"""Anonimização mínima para levar exames do InCor para fora do hospital.

Remove nome, IDs, nascimento, nº de acesso, médicos, instituição, datas e todas as
tags privadas; troca os UIDs de forma determinística (o mesmo UID original vira
sempre o mesmo UID novo, então as séries continuam ligadas ao estudo). Mantém o
que o VNE precisa: descrição da série, ImageType, geometria, TI, TriggerTime e o
horário de aquisição (sem a data), que separa pré de pós-contraste.

Não substitui a revisão do CEP/encarregado de dados: confira uma amostra antes de enviar.
"""
from __future__ import annotations

import hashlib
import os

import pydicom
from pydicom.uid import UID

APAGAR = [
    "PatientName", "PatientID", "OtherPatientIDs", "OtherPatientIDsSequence", "OtherPatientNames",
    "PatientBirthDate", "PatientBirthTime", "PatientAddress", "PatientTelephoneNumbers",
    "PatientMotherBirthName", "MedicalRecordLocator", "IssuerOfPatientID", "AccessionNumber",
    "ReferringPhysicianName", "PerformingPhysicianName", "NameOfPhysiciansReadingStudy",
    "OperatorsName", "RequestingPhysician", "InstitutionName", "InstitutionAddress",
    "InstitutionalDepartmentName", "StationName", "DeviceSerialNumber", "StudyID",
    "RequestAttributesSequence", "ReferencedPerformedProcedureStepSequence",
    "StudyDate", "SeriesDate", "AcquisitionDate", "AcquisitionDateTime", "ContentDate", "InstanceCreationDate",
    "PerformedProcedureStepStartDate", "PerformedProcedureStepID", "AdmissionID",
    "PatientComments", "ImageComments", "StudyComments", "AdditionalPatientHistory",
]
UIDS = ["StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID",
        "ReferencedSOPInstanceUID", "MediaStorageSOPInstanceUID"]
RAIZ = "2.25."


def _novo_uid(uid: str, segredo: str) -> str:
    h = hashlib.sha256((segredo + str(uid)).encode()).hexdigest()
    return RAIZ + str(int(h[:30], 16))


def anonimizar_arquivo(ent: str, sai: str, codigo: str, segredo: str):
    ds = pydicom.dcmread(ent)
    ds.remove_private_tags()
    for t in APAGAR:
        if t in ds:
            delattr(ds, t)
    ds.PatientName = codigo
    ds.PatientID = codigo
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "vne-incor anonimizar 0.1"
    for el in ds.iterall():
        if el.keyword in UIDS and el.value:
            el.value = UID(_novo_uid(el.value, segredo))
    if "MediaStorageSOPInstanceUID" in ds.file_meta:
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    os.makedirs(os.path.dirname(sai), exist_ok=True)
    ds.save_as(sai)


def anonimizar_pasta(ent: str, sai: str, codigo: str, segredo: str, filtro=None, log=print) -> int:
    """Copia os DICOM de `ent` anonimizados para `sai`. `filtro(ds)` escolhe as séries."""
    n = 0
    for d, _, arqs in os.walk(ent):
        for a in arqs:
            p = os.path.join(d, a)
            try:
                cab = pydicom.dcmread(p, stop_before_pixels=True)
            except Exception:
                continue
            if "SOPInstanceUID" not in cab or (filtro and not filtro(cab)):
                continue
            serie = _novo_uid(cab.get("SeriesInstanceUID", "x"), segredo)[-12:]
            anonimizar_arquivo(p, os.path.join(sai, serie, f"{n:05d}.dcm"), codigo, segredo)
            n += 1
    log(f"{n} imagens anonimizadas em {sai}")
    return n


def filtro_vne(ds) -> bool:
    """Só as séries que o VNE usa: cine, MOLLI/mapa T1 e PSIR."""
    d = str(ds.get("SeriesDescription", "")).upper()
    return any(k in d for k in ("CINE", "T1", "MOLLI", "PSIR")) and "TORAX" not in d
