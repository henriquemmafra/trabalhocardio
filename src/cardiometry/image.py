import os, math, json
import pydicom
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import numpy.typing as npt
from shapely import Polygon, Point, LineString
from dataclasses import dataclass, field, fields
from datetime import datetime
from operator import attrgetter
from functools import cached_property, cache, partial
from collections import Counter
from pydicom.datadict import keyword_dict
from matplotlib.colors import Normalize
from math import nan
from cardiometry import config, logger
from cardiometry.evaluation import (
    LVEvaluation, RVEvaluation, LAEvaluation, RAEvaluation, LVLAXEvaluation,
    RVLAXEvaluation, MappingEvaluation, LGEEvaluation, FatEvaluation,
    MappingStackEvaluation, LGEStackEvaluation, FatStackEvaluation
)
from cardiometry.annotation import (
    ImageAnnotation, Annotations, LAXAnnotation, preprocess_fat_anno
)
from cardiometry.metric import Hd
from cardiometry.types import UnitFloat, Modality
from cardiometry.utils.interactive import Plot
from cardiometry.utils.colors import t1_cmap, t2_cmap
from cardiometry.utils.dicom import cast_tag, image_tags, read_frame
from cardiometry.utils.geometry import midpoint, positions_by_lax_reference, scale
from cardiometry.utils.statistics import BodySurfaceArea
from typing import (
    Generic, TypeVar, Iterator, Literal, Sequence, ClassVar, Any,
    overload, get_args, cast
)
from typing_extensions import Self
from matplotlib.colors import Colormap
from matplotlib.axes import Axes


@dataclass
class Patient:
    """
    Class for patient specific information.
    Usually initalized using the class methods from_path or from_dataset.

    Args:
        PatientName (str): Patient's full name.
        PatientBirthDate (str): Birth date of the Patient.
        PatientSex (str, optional): Sex of the Patient. Can be M (male), F (female) or O (other).
        PatientAge: (int | float, optional): Age of the Patient. Defaults to nan.
        PatientSize (float, optional): Length or size of the Patient, in meters. Defaults to nan.
        PatientWeight (float, optional): Weight of the Patient, in kilograms. Defaults to nan.
    """
    PatientName: str = ''       # anonymised exams may omit name and birth date
    PatientBirthDate: str = ''
    PatientSex: str = 'O'
    PatientAge: int | float = nan
    PatientSize: float = nan
    PatientWeight: float = nan
    _dicom_tags: ClassVar[list[str]] # automatically populated with valid kws

    def __post_init__(self) -> None:
        # can be none or 0
        if not self.PatientSize: self.PatientSize = nan
        if not self.PatientWeight: self.PatientWeight = nan

    @classmethod
    def from_path(cls: type[Self], path: str) -> Self:
        """
        Initialize a Patient instance from a DICOM file path

        Args:
            path (str): DICOM file path

        Returns:
            Self: Patient instance
        """
        ds = pydicom.dcmread(path, specific_tags=cls._dicom_tags)
        return cls.from_dataset(ds)
    
    @classmethod
    def from_dataset(cls: type[Self], ds: pydicom.Dataset) -> Self:
        """
        Initialize a Patient instance from a Pydicom Dataset instance

        Args:
            ds (pydicom.Dataset): Dataset instance

        Returns:
            Self: Patient instance
        """
        tags = {k: cast_tag(ds[k]) for k in cls._dicom_tags if k in ds}
        return cls(**tags)

    @cached_property
    def H(self) -> UnitFloat: # defaults to nan
        """Patient Height, in metes."""
        return UnitFloat(self.PatientSize, 'm')

    @cached_property
    def BMI(self) -> UnitFloat: # defaults to nan
        """Body mass index, in kg/m²."""
        return UnitFloat(self.PatientWeight / self.PatientSize**2, 'kg/m²')

    @cached_property
    def BSA(self) -> UnitFloat:
        """Body surface area, in m²"""
        method = getattr(BodySurfaceArea, config['DEFAULT']['BSA'])
        return UnitFloat(method(self.PatientSize, self.PatientWeight), 'm²')

# Performance boost
Patient._dicom_tags = [f.name for f in fields(Patient) if f.name in keyword_dict]


@dataclass()
class Image:
    """
    Class for a single image (one DICOM frame).
    Usually initalized using the class methods from_path or from_dataset.
    """
    StudyInstanceUID: str
    SeriesInstanceUID: str
    SOPInstanceUID: str
    InstanceNumber: int
    ImageType: tuple[str, ...]
    ImageOrientationPatient: tuple[float, float, float, float, float, float]
    ImagePositionPatient: tuple[float, float, float]
    PixelSpacing: tuple[float, float]
    SliceThickness: float
    pixel_array: npt.NDArray = field(repr=False)
    SeriesDescription: str | None = None
    phase: int | None = None
    slice: int | None = None
    RescaleIntercept: int | None = field(default=None, repr=False)
    RescaleSlope: float | None = field(default=None, repr=False)
    WindowCenter: float | None = field(default=None, repr=False)
    WindowWidth: float | None = field(default=None, repr=False)
    NominalInterval: float = field(default=nan, repr=False)
    AcquisitionDate: str | None = field(default=None, repr=False)
    AcquisitionTime: str | None = field(default=None, repr=False)
    TimezoneOffsetFromUTC: str | None = field(default=None, repr=False)
    _anno: ImageAnnotation = field(default_factory=lambda: ImageAnnotation(), repr=False)
    _path: str | None = field(default=None, repr=False)
    _dicom_tags: ClassVar[list[str]] # automatically populated with valid kws
    _apply_windowing: ClassVar[bool] = True # set default for get_images() and plot()

    @classmethod
    def from_path(
        cls: type[Self],
        path: str,
        annos: str | ImageAnnotation | dict[str, ImageAnnotation] | None = None
    ) -> list[Self]:
        """Initialize Image instances from a DICOM file path

        Args:
            path (str): DICOM file path
            annos (str | ImageAnnotation | dict[str, ImageAnnotation], optional):
                can be either a path to a folder containing ImageAnnotation files or an
                ImageAnnotation instance or a mapping of SOPInstanceUID to ImageAnnotation

        Returns:
            list[Self]: a list of Image instances for every DICOM frame
        """
        specific_tags = cls._dicom_tags + image_tags
        ds = pydicom.dcmread(path, specific_tags=specific_tags)
        return cls.from_dataset(ds, annos, path)

    @classmethod
    def from_dataset(
        cls: type[Self],
        ds: pydicom.Dataset,
        annos: str | ImageAnnotation | dict[str, ImageAnnotation] | None = None,
        path: str | None = None,
    ) -> list[Self]:
        """Initialize Image instances from a Pydicom Dataset instance

        Args:
            ds (pydicom.Dataset): DICOM file path
            annos (str | ImageAnnotation | dict[str, ImageAnnotation], optional):
                can be either a path to a folder containing ImageAnnotation files or an
                ImageAnnotation instance or a mapping of SOPInstanceUID to ImageAnnotation
            path (str, optional): path to the DICOM file for lazy loading of additional information

        Returns:
            list[Self]: a list of Image instances for every DICOM frame
        """
        
        def create_instance(tags: dict[str, Any]) -> Self:
            anno = ImageAnnotation()
            if isinstance(annos, str):
                anno_path = os.path.join(
                    annos, tags['StudyInstanceUID'], f"{tags['SOPInstanceUID']}.json"
                )
                if os.path.exists(anno_path):
                    anno = ImageAnnotation.from_json(anno_path)
            elif isinstance(annos, dict):
                if tags['SOPInstanceUID'] in annos:
                    anno = annos[tags['SOPInstanceUID']]
            elif isinstance(annos, ImageAnnotation):
                anno = annos
            instance = cls(**tags, _anno=anno, _path=path)
            if path is None:
                setattr(instance, 'patient', Patient.from_dataset(ds))
            return instance
        
        dicom_tags = {tag: cast_tag(ds[tag]) for tag in cls._dicom_tags if tag in ds}
        
        if 'PerFrameFunctionalGroupsSequence' in ds:
            instances = []
            n_frames = cast_tag(ds['NumberOfFrames'])
            if n_frames > 1 and annos:
                assert isinstance(annos, (str, dict)),\
                    'annos has to be either a path or dictionary for multiframe dicoms'
            for i, frame in enumerate(ds.PerFrameFunctionalGroupsSequence):
                tags = dicom_tags | read_frame(frame)
                tags['SOPInstanceUID'] = tags['SOPInstanceUID'] + f'_frame{i}'
                tags['phase'] = tags.pop('TemporalPositionIndex') - 1
                tags['pixel_array'] = ds.pixel_array[i] if n_frames > 1 else ds.pixel_array
                instances.append(create_instance(tags))
            return instances
        
        # Classic single frame DICOM
        dicom_tags['pixel_array'] = ds.pixel_array
        return [create_instance(dicom_tags)]

    @property  # read-only
    def anno(self) -> Annotations:
        """ImageAnnotation instance"""
        return cast(Annotations, self._anno)
    
    def get_image(self, rescale: bool = True, window: bool | None = None) -> npt.NDArray:
        """Applies pixel value transformations and returns the pixel data

        Args:
            rescale (bool, optional): apply linear transformation (should be almost always True). Defaults to True.
            window (bool, optional): apply windowing. Defaults to the _apply_windowing class variable.

        Returns:
            npt.NDArray: pixel array
        """
        if window is None: window = self._apply_windowing
        image = self.pixel_array
        if rescale and self.RescaleIntercept is not None and self.RescaleSlope is not None:
            image = self.pixel_array * self.RescaleSlope + self.RescaleIntercept
        if window and self.WindowCenter is not None and self.WindowWidth is not None:
            min_val, max_val = 0, 255
            below = image <= (self.WindowCenter - 0.5) - (self.WindowWidth - 1)/2
            above = image >  (self.WindowCenter - 0.5) + (self.WindowWidth - 1)/2
            image = (
                ((image - self.WindowCenter - 0.5) / (self.WindowWidth - 1) + 0.5)
                * (max_val - min_val)
                + min_val
            )
            image[below] = min_val
            image[above] = max_val
        return image

    @cached_property
    def patient(self) -> 'Patient':
        if not self._path: raise ValueError('path not set for lazy loading patient info')
        return Patient.from_path(self._path)

    @cached_property
    def Normal(self) -> tuple[float, float, float]:
        """Normal unit vector along z axis of image"""
        iop = np.asarray(self.ImageOrientationPatient, dtype=np.float32)
        return tuple(np.cross(iop[:3], iop[3:]))

    @cached_property
    def SliceLocation(self) -> float:
        """Calculate slice location from IOP and IPP
        https://itk.org/pipermail/insight-users/2003-September/004762.html"""
        ipp = np.asarray(self.ImagePositionPatient, dtype=np.float32)
        return float(np.dot(ipp, self.Normal))

    @cached_property
    def HR(self) -> UnitFloat:
        """Heartrate in beats/minute calculated from the average R-R interval"""
        value = (60 / self.NominalInterval) * 1000 if self.NominalInterval else nan
        return UnitFloat(value, '/min.')

    @cached_property
    def AcquisitionDateTime(self) -> datetime | None:
        if not self.AcquisitionDate: return None
        timestring = f'T{self.AcquisitionTime}' if self.AcquisitionTime else ''
        if self.TimezoneOffsetFromUTC: timestring += self.TimezoneOffsetFromUTC
        return datetime.fromisoformat(self.AcquisitionDate + timestring)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def plot(
            self, ax: Axes | None = None, plot_annos: bool = True,
            cmap: Colormap | str = 'gray', set_data: bool = False, **kwargs
        ) -> None:
        if ax is None: ax = plt.gca()
        image = self.get_image()
        if set_data and ax.images: ax.images[0].set_data(image)
        else: ax.imshow(image, cmap=cmap, **kwargs,
                        extent=(0, image.shape[1], image.shape[0], 0.0))
        if plot_annos:
            self._anno.plot(ax)

    def area_by_geom(self, cont: str) -> float:
        """
        calculate area for annotation.

        Args:
            cont (str): key of annotation (e.g. lv_endo)

        Returns:
            float: area in square millimeters
        """
        if cont not in self.anno: return 0
        area = (Polygon(geom).area
                if isinstance((geom := self.anno[cont].geom), LineString)
                else geom.area)
        return (area * self.PixelSpacing[0] * self.PixelSpacing[1])

    def to_world(self, points: list[tuple[float, float]]) -> npt.NDArray:
        """
        convert from image coordinate system to world coordinate system.

        Args:
            points (list[tuple]): list of 2D points as [(x, y), ...] tuples in the image plane

        Returns:
            numpy.ndarray: 1D-Array of [(x, y, z), ...] coordinates
        """
        row_cosines = np.array(self.ImageOrientationPatient[:3], dtype=np.float32)
        col_cosines = np.array(self.ImageOrientationPatient[3:], dtype=np.float32)
        row_spacing, col_spacing = self.PixelSpacing

        M = np.column_stack((
            row_cosines * col_spacing,
            col_cosines * row_spacing,
            np.array(self.ImagePositionPatient, dtype=np.float32),
        ))

        points = np.c_[np.asarray(points), np.ones(len(points))].T
        world = M @ points
        
        return world.T

# Performance boost
Image._dicom_tags = [f.name for f in fields(Image) if f.name in keyword_dict]


@dataclass
class Mapping(Image):
    position_value: float | None = None
    _apply_windowing: ClassVar[bool] = False

    def __post_init__(self) -> None:
        self.evaluation = MappingEvaluation(self)
        self.modality = self._guess_modality()

    @property
    def modality(self) -> Modality:
        return self._modality

    @modality.setter
    def modality(self, value: Modality) -> None:
        assert isinstance(value, Modality), "value should be a cardiometry.types.Modality"
        if value == Modality.T1:
            cmap = t1_cmap
            norm = Normalize(0, 2000)
        elif value == Modality.T1_POST:
            cmap = t1_cmap
            norm = Normalize(0, 700)
        elif value == Modality.T2:
            cmap = t2_cmap
            norm = Normalize(0, 120)
        # TODO: add ECV
        self._modality = value
        self.plot = partial(
            self.plot, cmap=cmap, set_data=False, norm=norm
        )

    def _guess_modality(self) -> Modality:
        if 'T2' in self.ImageType or 'T2 Map' in self.ImageType:
            return Modality.T2
        if 'T1' in self.ImageType and self.SeriesDescription and _is_post_contrast(self.SeriesDescription):
            return Modality.T1_POST
        if self.SeriesDescription and 'ECV' in self.SeriesDescription:
            return Modality.ECV
        return Modality.T1
    
    def _guess_position(self) -> float | None:
        if self.SeriesDescription is None: return None
        aha_pos = {'bas': .83, 'mid': .5, 'mit': .5, 'api': .17}
        for pattern, pos in aha_pos.items():
            if pattern in self.SeriesDescription.lower():
                return pos
        return None
    
    @property
    def position(self) -> Literal['basal', 'midventricular', 'apical', 'apex', 'outside'] | None:
        if self.position_value is None: return None
        elif self.position_value < 0 or self.position_value > 1: return 'outside'
        elif self.position_value >= .66: return 'basal'
        elif self.position_value <= .33: return ('apex'
            if 'lv_myo' in self.anno and 'lv_endo' not in self.anno else 'apical')
        return 'midventricular'


def _is_post_contrast(description: str) -> bool:
    """post-contrast series names, e.g. 'T1 post', 'MAPA T1 SA POS GD', 'pós-contraste'"""
    import re
    return re.search(r'post|\bp[oó]s\b|p[oó]s[-_ ]?(gd|contr)|\bgd\b|gado', description.lower()) is not None


@dataclass
class LGE(Image):
    _apply_windowing: bool = False

    def __post_init__(self) -> None:
        self.evaluation = LGEEvaluation(self)


@dataclass
class Fat(Image):
    _apply_windowing: bool = False

    def __post_init__(self) -> None:
        self.evaluation = FatEvaluation(self)
        self._anno = preprocess_fat_anno(self._anno)


IT = TypeVar('IT', Image, Mapping, LGE, Fat)
class Stack(Generic[IT]):
    def __init__(self, images: list[IT]) -> None:
        if not any(images):
            raise ValueError('No images for stack')
        self._images = images
        self._make_stack()
        self.sop_mapping = {image.SOPInstanceUID: image for image in self.images}
        self.plot = Plot(self)

    @property
    def images(self) -> list[IT]:
        return self._images

    @property
    def patient(self) -> 'Patient':
        return self[0].patient

    @classmethod
    def from_paths(
        cls: type[Self],
        paths: Sequence[str],
        annos: str | dict[str, ImageAnnotation] | None = None,
        **kwargs,
    ) -> Self:
        image_cls = get_args(cls.__orig_bases__[0])[0] # type: ignore
        return cls([image for path in paths for image in image_cls.from_path(path, annos)], **kwargs)
    
    @classmethod
    def from_datasets(
        cls: type[Self],
        datasets: Sequence[pydicom.Dataset],
        annos: str | dict[str, ImageAnnotation] | None = None,
        **kwargs,
    ) -> Self:
        image_cls = get_args(cls.__orig_bases__[0])[0] # type: ignore
        return cls([image for ds in datasets for image in image_cls.from_dataset(ds, annos)], **kwargs)

    @cached_property
    def HR(self) -> UnitFloat:
        """mean heart rate over all slices at phase 0"""
        mean_HR = sum(i.HR for i in self[0, :]) / self.n_slices
        return UnitFloat(mean_HR, '/min.')

    @overload
    def __getitem__(self, key: tuple[int, int] | str | int) -> IT: ...

    @overload
    def __getitem__(
        self, key: tuple[int, slice] | tuple[slice, int] | tuple[slice, slice]
    ) -> npt.NDArray: ...

    def __getitem__(
            self, key: tuple[int | slice, int | slice] | str | int
        ) -> IT | npt.NDArray:
        if isinstance(key, tuple): return self.p_s_mapping[key]
        if isinstance(key, str): return self.sop_mapping[key]
        if isinstance(key, int): return self.images[key]
        raise KeyError(f'{self.patient.PatientName}: {key} does not exist')

    def __contains__(self, key: IT | str) -> bool:
        return key in self.images or key in self.sop_mapping

    def __len__(self) -> int:
        return len(self.images)

    def __iter__(self) -> Iterator[IT]:
        yield from self.images

    def _check_orientation(self) -> None:
        IOPs = {
            tuple(round(v, 2) for v in i.ImageOrientationPatient)
            for i in self.images
        }
        if len(IOPs) != 1:
            patient = self.images[0].patient.PatientName
            raise ValueError(f'{patient}: Arbitrary orientations {IOPs}')

    def _make_stack(self) -> None:
        self._check_orientation()
        slices = Counter([i.SliceLocation for i in self.images])

        if len(set(slices.values())) != 1:
            patient = self.images[0].patient.PatientName
            raise ValueError(
                f'{patient}: Arbitrary number of phases or duplicate series {slices}'
            )

        self.n_phases = next(iter(slices.values()))
        self.n_slices = len(slices)
        self.p_s_mapping = np.zeros((self.n_phases, self.n_slices), dtype=object)
        slices = sorted(slices.keys())  # apex -> base list of slice locations

        instances_per_slice = {
            sl: sorted([(i.phase if i.phase is not None else i.InstanceNumber)
                        for i in self.images if i.SliceLocation == sl])
            for sl in slices
        }

        if any(
            len(set(instances)) != len(instances)
            for instances in instances_per_slice.values()
        ):
            patient = self.images[0].patient.PatientName
            raise ValueError(
                f'{patient}: multiple instances at same slice location {instances_per_slice}'
            )

        for i in self:
            i.slice = slices.index(i.SliceLocation)
            phase = i.phase if i.phase is not None else i.InstanceNumber
            i.phase = instances_per_slice[i.SliceLocation].index(phase)
            self.p_s_mapping[i.phase, i.slice] = i

        # sort image list in place (do not remove!)
        self.images.sort(key=attrgetter('slice', 'phase'))

        self.spacings = [y - x for x, y in zip(slices, slices[1:])]

        rounded_spacings = {round(spacing, 1) for spacing in self.spacings}
        if len(rounded_spacings) > 1:
            patient = self.images[0].patient.PatientName
            logger.warning(
                f'{patient}: Arbitrary slice spacing: {rounded_spacings}; locations: {slices}'
            )

    def _areas_by_phase(self, phase: int, cont: str) -> list[float]:
        return [i.area_by_geom(cont) for i in self[phase, :]]

    def volume_by_phase(self, phase: int, cont: str, interpolate_conts: bool = True) -> float:
        """calculate volume for annotation 

        Args:
            phase (int): temporal index / cardiac phase
            cont (str): key of annotation (e.g. lv_endo)
            interpolate_conts (bool, optional): interpolate volumes for missing annotation
                inbetween slices with existing annotations. Defaults to True.

        Returns:
            float: volume in milliliters
        """
        # print(f'call to volume by phase {phase} for {cont}')
        areas = self._areas_by_phase(phase, cont)
        if not any(areas): return 0
        volumes = []
        if cont.startswith('_lge'): # TODO: IMPLEMENT THIS FOR FAT
            apex = next(j for j in range(self.n_slices) if 'lv_myo' in self[phase, j].anno)
            base = next(j for j in reversed(range(self.n_slices)) if 'lv_myo' in self[phase, j].anno)
        else:
            apex = next(j for j in range(self.n_slices) if areas[j])
            base = next(j for j in reversed(range(self.n_slices)) if areas[j])

        for i, area in enumerate(areas[apex : base + 1]):
            current = apex + i
            slice_thickness = self[phase, current].SliceThickness
            gap_apical = (
                (self.spacings[current - 1] - slice_thickness) / 2
                if current != apex else 0
            )
            gap_basal = (
                (self.spacings[current] - slice_thickness) / 2
                if current != base else 0
            )

            # negative/smaller gaps cancel out repeated/overlapping slices
            height = slice_thickness + gap_basal + gap_apical

            if area:
                volumes.append(area * height)
            elif interpolate_conts:
                last_index, last_manual_area = next(
                    (current - 1 - i, a)
                    for i, a in enumerate(reversed(areas[:current]))
                    if a
                )
                next_index, next_manual_area = next(
                    (current + 1 + i, a)
                    for i, a in enumerate(areas[current + 1 :])
                    if a
                )
                d_last = sum(self.spacings[last_index:current])
                d_next = sum(self.spacings[current:next_index])
                d_total = d_last + d_next
                area = ((last_manual_area * d_next / d_total) +
                        (next_manual_area * d_last / d_total))
                volumes.append(area * height)

        return sum(volumes) / 1000 # 1000 mm3 = 1 ml

    def to_json(self) -> str:
        return json.dumps({
            'phases': self.n_phases,
            'slices': self.n_slices,
            'images': {
                (i.phase, i.slice): i.SOPInstanceUID
                for i in self.images
            }
        })
    
    def to_nifti(self, out_path: str, rescale: bool = True) -> None:
        """export stack to a NIfTI file

        Args:
            out_path (str): path for generated NIfTI file
            rescale (bool, optional): apply linear voxel value transformation. Defaults to True.
        """
        ref_img = self[0, 0]
        height, width = ref_img.pixel_array.shape
        # Array: (x, y, z, t)
        volume = np.zeros((width, height, self.n_slices, self.n_phases), dtype=np.float32)
        for phase in range(self.n_phases):
            for slice_idx in range(self.n_slices):
                img_data = self[phase, slice_idx].get_image(rescale=rescale)
                volume[:, :, slice_idx, phase] = img_data.T  # (y, x) → (x, y)

        row_cosines = np.array(ref_img.ImageOrientationPatient[:3])
        col_cosines = np.array(ref_img.ImageOrientationPatient[3:])
        dx, dy = ref_img.PixelSpacing # (row, col)
        dz = np.mean(self.spacings)

        affine = np.eye(4, dtype=np.float32)
        affine[:3, 0] = row_cosines * dy
        affine[:3, 1] = col_cosines * dx
        affine[:3, 2] = np.array(ref_img.Normal) * dz
        affine[:3, 3] = ref_img.ImagePositionPatient
        affine[:2, :] *= -1 # invert global x and y

        nifti_img = nib.Nifti1Image(volume, affine) # type: ignore
        nifti_img.header['pixdim'][1:4] = [dx, dy, dz]
    
        nib.save(nifti_img, out_path) # type: ignore


class SAX(Stack[Image]):
    def __init__(self, images: list[Image]) -> None:
        super().__init__(images)
        self.LV = LVEvaluation(self)
        self.RV = RVEvaluation(self)


class LAXMonoplane(Stack[Image]):
    def __init__(self, images: list[Image]) -> None:
        super().__init__(images)
        if self.n_slices != 1:
            raise ValueError(
                f'{self.patient.PatientName}: Too many slices ({self.n_phases}) for LAX'
            )
        self.LV = LVLAXEvaluation(self)
        self.LA = LAEvaluation(self)
        self.RV = RVLAXEvaluation(self)
        self.RA = RAEvaluation(self)

    @cache  # for biplane calculation
    def _baso_apical_length(
        self, phase: int, cont: str,
        method: Literal['LANDMARKS', 'EXTENT'] = config['DEFAULT']['LAXVolumeMethod'] # type: ignore
    ) -> float:
        image = self[phase, 0]
        anno = cast(LAXAnnotation, image.anno[cont])
        if method == 'LANDMARKS':
            if anno.geom.is_closed:
                logger.error(f'{self.patient.PatientName}: {cont} volume calculation in phase {phase} '
                             'uses a closed contour without LAX base landmarks')
                return nan
            base_center = midpoint(Point(anno.geom.coords[0]), Point(anno.geom.coords[-1]))
            return Hd(base_center, anno.geom, image.PixelSpacing)
        if method == 'EXTENT':
            if (name := f'{cont[:2]}_extent') not in image.anno:
                logger.error(f'{self.patient.PatientName}: No {name} '
                             f'for {cont} volume calculation in phase {phase}')
                return nan
            points = image.anno[name].geom.geoms
            if len(points) != 3:
                logger.error(f'{self.patient.PatientName}: {name} must contain two base points '
                             f'and one apex for {cont} volume calculation in phase {phase}')
                return nan
            base1, base2, apex = points
            base_center = midpoint(base1, base2)
            base_center, apex = scale(image.PixelSpacing, base_center, apex)
            return base_center.distance(apex)

    @cache  # for biplane calculation
    def _valve_radius_height_by_phase(self, phase: int, cont: str) -> tuple[float, float]:
        image = self[phase, 0]
        anno = cast(LAXAnnotation, image.anno[cont])
        if not anno.valve_tip:
            # a missing valve tip is common (e.g. CineDeck exports): the valve volume is then 0
            logger.debug(f'{self.patient.PatientName}: {cont} in phase {phase} has no valve tip')
            return 0, 0
        p1, p2, p3 = scale(
            image.PixelSpacing,
            Point(anno.geom.coords[0]),
            Point(anno.geom.coords[-1]),
            anno.valve_tip
        )
        height = midpoint(p1, p2).distance(p3)
        if Polygon(anno.geom).contains(anno.valve_tip): height = -height
        radius = p1.distance(p2) / 2
        return radius, height

    def valve_volume_by_phase(self, phase: int, cont: str) -> float:
        """calculate valve volume (cone) for annotation 

        Args:
            phase (int): temporal index / cardiac phase
            cont (str): key of annotation (e.g. lv_lax_endo)

        Returns:
            float: volume in milliliters
        """
        if not int(config['DEFAULT']['UseLAXValve']): return 0
        radius, height = self._valve_radius_height_by_phase(phase, cont)
        return ((1/3) * math.pi * radius**2 * height) / 1000
    
    def volume_by_phase(self, phase: int, cont: str) -> float:
        """calculate volume (rotational ellipsoid ± valve opening volume) for annotation

        Args:
            phase (int): temporal index / cardiac phase
            cont (str): key of annotation (e.g. lv_lax_endo)

        Returns:
            float: volume in milliliters
        """
        image = self[phase, 0]
        area = image.area_by_geom(cont)
        if not area: return 0
        L = self._baso_apical_length(phase, cont)
        if math.isnan(L): return 0
        volume = ((8/(3*math.pi)) * area**2 / L) / 1000
        if cont != 'lv_lax_epi':
            volume += self.valve_volume_by_phase(phase, cont)
        return volume


class LAXBiplane:
    def __init__(self, LAX1: LAXMonoplane, LAX2: LAXMonoplane):
        self.LAX1 = LAX1
        self.LAX2 = LAX2
        if LAX1.n_phases == LAX2.n_phases: self.n_phases = LAX1.n_phases
        else: raise ValueError(f'Number of monoplane phases (LAX1: {LAX1.n_phases}, '
                               f'LAX2: {LAX2.n_phases}) for biplane stack do not match')
        self.patient = LAX1.patient
        self.HR = UnitFloat((LAX1.HR + LAX2.HR) / 2, '/min.')
        self.LV = LVLAXEvaluation(self)
        self.LA = LAEvaluation(self)

    def _areas_by_phase(self, phase: int, cont: str) -> list[float]:
        area1 = self.LAX1[phase, 0].area_by_geom(cont)
        area2 = self.LAX2[phase, 0].area_by_geom(cont)
        if bool(area1) is not bool(area2):
            logger.error(f'{self.patient.PatientName}: Cannot calculate biplane area '
                         f'for {cont} in phase {phase} due to missing contours in one view')
        return [(area1 + area2) / 2 if area1 and area2 else 0]

    def valve_volume_by_phase(self, phase: int, cont: str) -> float:
        """calculate valve volume (cone) for annotation 

        Args:
            phase (int): temporal index / cardiac phase
            cont (str): key of annotation (e.g. lv_endo)

        Returns:
            float: volume in milliliters
        """
        if not int(config['DEFAULT']['UseLAXValve']): return 0
        r1, h1 = self.LAX1._valve_radius_height_by_phase(phase, cont)
        r2, h2 = self.LAX2._valve_radius_height_by_phase(phase, cont)
        return ((1/3)*math.pi * r1 * r2 * ((h1+h2)/2)) / 1000
    
    def volume_by_phase(self, phase: int, cont: str) -> float:
        """calculate volume (rotational ellipsoid ± valve opening volume) for annotation 

        Args:
            phase (int): temporal index / cardiac phase
            cont (str): key of annotation (e.g. lv_lax_endo)

        Returns:
            float: volume in milliliters
        """
        area1 = self.LAX1[phase, 0].area_by_geom(cont)
        area2 = self.LAX2[phase, 0].area_by_geom(cont)
        if bool(area1) != bool(area2):
            logger.error(f'{self.patient.PatientName}: Cannot calculate biplane volume '
                         f'for {cont} in phase {phase} due to missing contours in one view')
        if not (area1 and area2): return 0
        L1 = self.LAX1._baso_apical_length(phase, cont)
        L2 = self.LAX2._baso_apical_length(phase, cont)
        if math.isnan(L1) or math.isnan(L2): return 0
        volume = ((8/(3*math.pi)) * area1 * area2 / ((L1+L2)/2)) / 1000
        if cont != 'lv_lax_epi':
            volume += self.valve_volume_by_phase(phase, cont)
        return volume


class MappingStack(Stack[Mapping]):
    def __init__(
        self, images: list[Mapping], lax_ref: Image | None = None
    ) -> None:
        super().__init__(images)  # resorts images
        if self.n_phases != 1:
            raise ValueError(f'{self.patient.PatientName}: Too many phases ({self.n_phases})')
        if len(set(i.modality for i in self)) > 1:
            raise ValueError(f'{self.patient.PatientName}: Multiple mapping modalities')
        self.modality = self[0].modality
        self._lax_ref = lax_ref
        self._set_position()
        self.evaluation = MappingStackEvaluation(self)

    @property
    def lax_ref(self) -> Image | None:
        return self._lax_ref

    @classmethod
    def from_paths(
        cls: type[Self], paths: Sequence[str],
        annos: str | dict[str, ImageAnnotation] | None = None,
        lax_ref: Image | None = None,
    ) -> Self:
        return super().from_paths(paths, annos, lax_ref=lax_ref)

    def _check_orientation(self):
        plane_normals = list({i.Normal for i in self.images})
        if (len(plane_normals) == 1): return
        plane_angles = [
            np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))
            for a, b in zip(plane_normals[:-1], plane_normals[1:])
        ]
        if any([v > 0.1 for v in plane_angles]):
            patient = self.images[0].patient.PatientName
            msg = f'{patient}: Plane angles differ by > 0.1 rad: {plane_angles}'
            if config['MAPPING'].getboolean('AllowNonParallel', fallback=False):
                # mapping slices are often planned individually (e.g. basal and mid);
                # each slice is evaluated on its own, so only warn
                logger.warning(msg)
                return
            raise ValueError(msg)

    def _set_position(self):
        def _guess_positions() -> list[float | None]:
            logger.warning(f'{self.patient.PatientName}: Guessing map positions is discouraged; '
                           'please provide a suitable LAX reference')
            if len(self) >= 3:
                mean_spacing = sum(self.spacings) / len(self)
                first, last = self.images[0].SliceLocation, self.images[-1].SliceLocation
                extent = last - first + mean_spacing
                return [(image.SliceLocation - first + mean_spacing/2) / extent
                        for image in self.images]
            pos_by_desc = [i._guess_position() for i in self.images]
            if (any([p is None for p in pos_by_desc]) or pos_by_desc != sorted(pos_by_desc)): # type: ignore
                return pos_by_desc
            logger.error(f'{self.patient.PatientName}: Could not guess positions')
            return []

        positions = (positions_by_lax_reference(self.images, self.lax_ref)
                     if self.lax_ref else _guess_positions())
        for image, pos in zip(self.images, positions):
            image.position_value = pos


class LGEStack(Stack[LGE]):
    def __init__(self, images: list[LGE], lax_ref: IT | None = None) -> None:
        super().__init__(images)  # resorts images
        if self.n_phases != 1:
            raise ValueError(f'{self.patient.PatientName}: Too many phases: {self.n_phases}')
        self.evaluation = LGEStackEvaluation(self)


class FatStack(Stack[Fat]):
    def __init__(self, images: list[Fat]) -> None:
        super().__init__(images)  # resorts images
        if self.n_phases != 1:
            raise ValueError(f'{self.patient.PatientName}: Too many phases: {self.n_phases}')
        self.evaluation = FatStackEvaluation(self)
