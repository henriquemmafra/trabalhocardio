from typing import Any, TypeVar
from pydicom.dataelem import DataElement


def cast_tag(tag: DataElement) -> Any:
    """convert pydicom data element to built-in python type"""

    def age(age_string: str) -> int | float:
        """convert 4-character dicom age string to integer or float for age in years"""
        match age_string[-1]:
            case 'Y': return int(age_string[:-1])
            case 'M': return float(age_string[:-1]) / 12
            case 'W': return float(age_string[:-1]) / 52
            case 'D': return float(age_string[:-1]) / 365
            case _: raise ValueError(f'Unknown age string format {age_string}')

    vr_2_type = {
        'IS': int,    # integer string
        'UL': int,    # unsigned long
        'SL': int,    # signed long
        'US': int,    # unsigned short
        'SS': int,    # signed short
        'DS': float,  # decimal string
        'FS': float,  # floating point single
        'FD': float,  # floating point double (python float can hold a C double)
        'AS': age,    # age string
    }

    if tag.VM == 0 or tag.value is None:
        return None
    
    return (
        vr_2_type.get(tag.VR, str)(tag.value) # str as default
        if tag.VM <= 1
        else tuple(vr_2_type.get(tag.VR, str)(v) for v in tag.value)
    )


image_tags: list[str] = [
    'PixelData',
    'BitsAllocated',
    'Rows',
    'Columns',
    'SamplesPerPixel',
    'PhotometricInterpretation',
    'PixelRepresentation',
    'BitsStored',
    'NumberOfFrames',
    'PerFrameFunctionalGroupsSequence',
]

def read_frame(frame: DataElement) -> dict[str, Any]:
    frame_tags = {
        'ImageOrientationPatient': frame[0x00209116][0][0x00200037],
        'ImagePositionPatient': frame[0x00209113][0][0x00200032],
        'PixelSpacing': frame[0x00289110][0][0x00280030],
        'SliceThickness': frame[0x00289110][0][0x00180050],
        'RescaleIntercept': frame[0x00289145][0][0x00281052],
        'RescaleSlope': frame[0x00289145][0][0x00281053],
        'WindowCenter': frame[0x00289132][0][0x00281050],
        'WindowWidth': frame[0x00289132][0][0x00281051],
        'TemporalPositionIndex': frame[0x00209111][0][0x00209128],
        # 'InStackPositionNumber': frame[0x00209111][0][0x00209057],
    }
    if 0x00189118 in frame and 0x00209251 in frame[0x00189118][0]:
        frame_tags['NominalInterval'] = frame[0x00189118][0][0x00209251]
    return {k: cast_tag(v) for k, v in frame_tags.items()}


T = TypeVar('T')
def flatten(ls: list[T | list[T]]) -> list[T]:
    flat = []
    for item in ls:
        if isinstance(item, list): flat.extend(item)
        else: flat.append(item)
    return flat
