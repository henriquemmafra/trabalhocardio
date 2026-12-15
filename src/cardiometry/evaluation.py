import re, math
import numpy as np
import numpy.typing as npt
from functools import cached_property, cache
from itertools import zip_longest
from shapely import (
    Polygon, Point, MultiPolygon, GeometryCollection, geometry,
    convex_hull, intersection,
)
from rasterio.features import shapes
from collections import defaultdict
from math import nan
from cardiometry import config, logger, default_offset, OffsetType
from cardiometry.annotation import ThresholdAnnotation, Annotation
from cardiometry.utils.interactive import AHAPlot, LGEPlot, LGEStackPlot, FatPlot, FatStackPlot, polar_plot
from cardiometry.utils.geometry import (
    rasterize_weights, angle_between_points, relative_erosion, polygon_segments, max_wall_thickness
)
from cardiometry.types import UnitFloat, UnitMeanStd, Scar, ScarVolume
from cardiometry.utils.statistics import weighted_mean, weighted_std
from matplotlib.axes import Axes
from typing import TYPE_CHECKING, Generic, TypeVar, Union, cast
if TYPE_CHECKING:
    from cardiometry.image import (
        SAX, LAXMonoplane, LAXBiplane, Mapping, LGE, Fat,
        MappingStack, LGEStack, FatStack, Image
    )


ST = TypeVar('ST', 'SAX', Union['LAXMonoplane', 'LAXBiplane'])


class FunctionEvaluation(Generic[ST]):
    cont: str
    result: list[str]

    def __init__(self, image_cls: ST) -> None:
        self.image_cls = image_cls

    def __getattr__(self, name: str) -> UnitFloat:
        # dynamic attributes for indexed results
        # __getattr__ is a fallback or error handler if get fails
        # prevent calling __getattr__ recursively by using __getattribute__
        if name.endswith('/BSA') or name.endswith('_BSA'):
            result = self.__getattribute__(name[:-4])
            return result / self.image_cls.patient.BSA
        if name.endswith('/H') or name.endswith('_H'):
            result = self.__getattribute__(name[:-2])
            return result / self.image_cls.patient.H
        raise AttributeError(
            f'{type(self).__name__} has no attribute {name}.', name=name
        )

    @cached_property
    def ED(self) -> int:
        """end-diastolic phase is the time of maximum ventricular filling
        at the end of the relaxation phase of the cardiac cycle"""
        return (
            self.volume_curve.index(max(v for v in self.volume_curve if v))
            if any(self.volume_curve) else -1
        )

    @cached_property
    def ES(self) -> int:
        """end-systolic phase is the time of minimal ventricular filling
        at the end of the contraction phase of the cardiac cycle"""
        return (
            self.volume_curve.index(min(v for v in self.volume_curve if v))
            if any(self.volume_curve) else -1
        )
    
    @property
    def EDV(self) -> UnitFloat:
        """end-diastolic volume"""
        volume = self.volume_curve[self.ED] if self.ED != -1 else nan
        return UnitFloat(volume, 'ml')
    
    @property
    def ESV(self) -> UnitFloat:
        """end-systolic volume"""
        volume = self.volume_curve[self.ES] if self.ES != -1 else nan
        return UnitFloat(volume, 'ml')

    @property
    def CI(self) -> UnitFloat:
        """cardiac index is defined as cardiac output by body surface area"""
        return UnitFloat(self.CO / self.image_cls.patient.BSA, 'l/min/m²')

    @property
    def CO(self) -> UnitFloat:
        """cardiac output is defined as left-ventricular stroke volume per minute"""
        return UnitFloat((self.SV * self.image_cls.HR) / 1000, 'l/min')

    @property
    def EF(self) -> UnitFloat:
        """ejection fraction is the volumetric fraction of blood ejected
        from a heart chamber with each contraction"""
        return UnitFloat((self.SV / self.EDV) * 100, '%')

    @property
    def SV(self) -> UnitFloat:
        """stroke volume is the amount of blood ejected
        from a heart chamber with each contraction"""
        return UnitFloat(self.EDV - self.ESV, 'ml')

    @cached_property
    def volume_curve(self) -> list[float]:
        """list of volumes for property 'cont' over all phases
        (not corrected for papillary muscle volume)"""
        return [
            self.image_cls.volume_by_phase(phase, self.cont)
            for phase in range(self.image_cls.n_phases)
        ]


class SAXEvaluation(FunctionEvaluation['SAX']):
    myo_cont: str
    pamu_cont: str

    @cached_property
    def EDV(self) -> UnitFloat:
        """end-diastolic volume"""
        pamu = self.EDPAMUMASS / 1.05 if not self.EDPAMUMASS.is_nan else 0
        return UnitFloat(super().EDV - pamu, 'ml')

    @cached_property
    def ESV(self) -> UnitFloat:
        """end-systolic volume"""
        pamu = self.ESPAMUMASS / 1.05 if not self.ESPAMUMASS.is_nan else 0
        return UnitFloat(super().ESV - pamu, 'ml')

    @cached_property
    def M(self) -> UnitFloat:
        """myocardial mass"""
        pamu = self.EDPAMUMASS if not self.EDPAMUMASS.is_nan else 0
        mass = (
            self.image_cls.volume_by_phase(self.ED, self.myo_cont) * 1.05 + pamu
            if self.ED != -1 else nan
        )
        return UnitFloat(mass, 'g')

    @cached_property
    def EDPAMUMASS(self) -> UnitFloat:
        """end-diastolic papillary muscle mass"""
        if int(config['DEFAULT']['IgnorePapillaryMuscles']): return UnitFloat(nan, 'g')
        mass = (
            self.image_cls.volume_by_phase(self.ED, self.pamu_cont) * 1.05
            if self.ED != -1 else nan
        )
        return UnitFloat(mass, 'g')

    @cached_property
    def ESPAMUMASS(self) -> UnitFloat:
        """end-systolic papillary muscle mass"""
        if int(config['DEFAULT']['IgnorePapillaryMuscles']): return UnitFloat(nan, 'g')
        mass = (
            self.image_cls.volume_by_phase(self.ES, self.pamu_cont) * 1.05
            if self.ES != -1 else nan
        )
        return UnitFloat(mass, 'g')
    
    @cached_property
    def MWT(self) -> UnitFloat:
        """maximal wall thickness"""
        mwt = []
        for im in self.image_cls[self.ED, :]:
            im = cast('Image', im)
            if self.myo_cont not in im.anno or 'lv_endo' not in im.anno: continue
            mwt.append(max_wall_thickness(
                poly=im.anno[self.myo_cont].geom,
                pixel_size=im.PixelSpacing,
                centr=convex_hull(im.anno['lv_endo'].geom).centroid,
                segments=1
            )[0])
        return max(mwt) if mwt else UnitFloat(nan, 'mm')


class AtriaEvaluation(FunctionEvaluation[Union['LAXMonoplane', 'LAXBiplane']]):

    @property
    def MAXAREA(self) -> UnitFloat:
        """maximal area"""
        area = self.image_cls._areas_by_phase(self.ED, self.cont)[0] if self.ED != -1 else nan
        return UnitFloat(area / 100, 'cm²')

    @property
    def MINAREA(self) -> UnitFloat:
        """minimal area"""
        area = self.image_cls._areas_by_phase(self.ES, self.cont)[0] if self.ES != -1 else nan
        return UnitFloat(area / 100, 'cm²')

    MAX = FunctionEvaluation.EDV
    MIN = FunctionEvaluation.ESV


class LVEvaluation(SAXEvaluation):
    cont = 'lv_endo'
    myo_cont = 'lv_myo'
    pamu_cont = 'lv_pamu'
    result = ['EDV', 'ESV', 'SV', 'EF', 'CO', 'CI', 'M',
              'EDV/H', 'EDV/BSA', 'ESV/H', 'ESV/BSA', 'SV/BSA', 'M/H', 'M/BSA']
    
    def plot_mwt(self, ax: Axes | None = None, segments: int = 18, cmap: str = 'GnBu'):
        values = []
        for im in self.image_cls[self.ED, :]:
            im = cast('Image', im)
            if self.myo_cont not in im.anno or self.cont not in im.anno:
                values.append([UnitFloat(nan, 'mm')])
            else:
                values.append(max_wall_thickness(
                    poly=im.anno[self.myo_cont].geom,
                    pixel_size=im.PixelSpacing,
                    centr=convex_hull(im.anno[self.cont].geom).centroid,
                    ref=im.anno['sax_ref'].geom if 'sax_ref' in im.anno else None,
                    segments=1 if 'sax_ref' not in im.anno else segments
                ))
        return polar_plot(ax, values, cmap=cmap, normalize=(0, 25))


class RVEvaluation(SAXEvaluation):
    cont = 'rv_endo'
    myo_cont = 'rv_myo'
    pamu_cont = 'rv_pamu'
    result = ['EDV', 'ESV', 'SV', 'EF', 'EDV/H', 'EDV/BSA', 'ESV/H', 'ESV/BSA', 'SV/BSA']


class LVLAXEvaluation(FunctionEvaluation[Union['LAXMonoplane', 'LAXBiplane']]):
    cont = 'lv_lax_endo'
    epi_cont = 'lv_lax_epi'
    result = ['EDV', 'ESV', 'SV', 'EF', 'M',
              'EDV/H', 'EDV/BSA', 'ESV/H', 'ESV/BSA', 'SV/BSA', 'M/H', 'M/BSA']
    
    @cached_property
    def M(self) -> UnitFloat:
        """myocardial mass"""
        if self.ED == -1: return UnitFloat(nan, 'g')
        epi = self.image_cls.volume_by_phase(self.ED, self.epi_cont)
        if not epi or epi != epi:  # no epicardial contour: no mass (was negative endo volume)
            return UnitFloat(nan, 'g')
        mass = (epi - (self.EDV - self.image_cls.valve_volume_by_phase(self.ED, self.cont))) * 1.05
        return UnitFloat(mass, 'g')


class RVLAXEvaluation:
    cont = 'rv_lax_endo'
    epi_cont = 'rv_lax_epi'
    result = ['MAXAREA', 'MINAREA', 'FAC']  # upstream listed EDAREA/ESAREA, which do not exist

    def __init__(self, image_cls: 'LAXMonoplane') -> None:
        self.image_cls = image_cls

    @property
    def MAXAREA(self) -> UnitFloat:
        """maximal area"""
        area = max(a for a in self.area_curve if a) if any(self.area_curve) else nan
        return UnitFloat(area / 100, 'cm²')

    @property
    def MINAREA(self) -> UnitFloat:
        """minimal area"""
        area = min(a for a in self.area_curve if a) if any(self.area_curve) else nan
        return UnitFloat(area / 100, 'cm²')
    
    @property
    def FAC(self) -> UnitFloat:
        """Fractional Area Change"""
        fac = (self.MAXAREA - self.MINAREA) / self.MAXAREA
        return UnitFloat(fac * 100, '%')
    
    @cached_property
    def area_curve(self) -> list[float]:
        """list of areas for property 'cont' over all phases"""
        return [
            self.image_cls._areas_by_phase(phase, self.cont)[0]
            for phase in range(self.image_cls.n_phases)
        ]


class LAEvaluation(AtriaEvaluation):
    cont = 'la'
    result = ['MAXAREA', 'MAX', 'SV', 'EF', 'MAX/H', 'MAX/BSA', 'SV/BSA']


class RAEvaluation(AtriaEvaluation):
    cont = 'ra'
    result = ['MAXAREA', 'MAX', 'SV', 'EF', 'MAX/H', 'MAX/BSA', 'SV/BSA']


class MappingEvaluation:
    def __init__(self, image_cls: 'Mapping') -> None:
        self.image_cls = image_cls
        self.lvm = image_cls.anno['lv_myo'].geom if 'lv_myo' in image_cls.anno else Polygon()
        self.ref = image_cls.anno['sax_ref'].geom if 'sax_ref' in image_cls.anno else Point()
        assert len(self.lvm.interiors) <= 1, 'LVM contains more than one interior'

    @cached_property
    def centr(self) -> Point:
        """centroid of inner contour (or convex hull if no inner contour exists)"""
        if 'lv_endo' in self.image_cls.anno:
            return self.image_cls.anno['lv_endo'].geom.centroid
        return convex_hull(self.lvm).centroid

    @cached_property
    def angle(self) -> float:
        """angle in degrees for the right ventricular insertion point"""
        return math.degrees(angle_between_points(self.centr, self.ref))

    def _pixel_values(self, geom: Polygon) -> tuple[npt.NDArray, npt.NDArray]:
        weights = rasterize_weights(geom, self.image_cls.pixel_array.shape)
        rel_img = self.image_cls.get_image()[weights != 0]
        weights = weights[weights != 0]
        return weights, rel_img

    @cache
    def _offset(self, offset: tuple[float, float]) -> Polygon:
        try:
            return relative_erosion(self.lvm, offset[0], offset[1], self.centr)
        except Exception as e:
            raise ValueError(f'{self.image_cls.patient.PatientName}: {e}')

    def _time(self, geom: Polygon) -> UnitMeanStd:
        if not geom: return UnitMeanStd(nan, nan, 'ms', min=nan, max=nan, area=UnitFloat(nan, 'cm²'))
        weights, rel_img = self._pixel_values(geom)
        mean = weighted_mean(rel_img, weights)
        std = weighted_std(rel_img, weights, mean)
        min = int(np.min(rel_img))
        max = int(np.max(rel_img))
        area = (
            float(np.sum(weights))
            * self.image_cls.PixelSpacing[0]
            * self.image_cls.PixelSpacing[1]
        )
        return UnitMeanStd(mean, std, 'ms', min=min, max=max, area=UnitFloat(area / 100, 'cm²'))

    def segments(
        self, n_segments: int = 6, offset: OffsetType = default_offset
    ) -> list[UnitMeanStd]:
        """calculate mean relaxation time derived from pixel values in n segments

        Args:
            n_segments (int, optional): number of segments. Defaults to 6.
            offset (OffsetType, optional): endo- and epicardial offset as a tuple. Default is set in config.ini.

        Returns:
            list[UnitMeanStd]: list of mean relaxation times per segment (segments are counted clockwise)
        """
        if not self.lvm or not self.ref:
            return [
                UnitMeanStd(nan, nan, 'ms', min=nan, max=nan, area=UnitFloat(nan, 'cm²'))
                for _ in range(n_segments)
            ]
        lvm = self._offset(offset)
        segs = polygon_segments(lvm, n_segments, self.ref, self.centr)
        self.image_cls.anno['segments'] = Annotation(GeometryCollection(segs))
        return [self._time(seg) for seg in segs]

    def slice(self, offset: OffsetType = default_offset) -> UnitMeanStd:
        """calculate mean relaxation time derived from pixel values

        Args:
            offset (OffsetType, optional): endo- and epicardial offset as a tuple. Default is set in config.ini.

        Returns:
            UnitMeanStd: mean realaxation time
        """
        lvm = self._offset(offset)
        return self._time(lvm)

    @cached_property
    def bloodpool(self) -> UnitMeanStd:
        """return relaxation time in the bloospool region of interest"""
        if 'bloodpool' not in self.image_cls.anno:
            return UnitMeanStd(nan, nan, 'ms', min=nan, max=nan, area=UnitFloat(nan, 'cm²'))
        return self._time(self.image_cls.anno['bloodpool'].geom)


class MappingStackEvaluation:
    result = ['Global', 'AHA']

    def __init__(self, image_cls: 'MappingStack') -> None:
        self.image_cls = image_cls
        self.plot_aha = AHAPlot(self)
    
    def plot_slices(self, ax: Axes | None = None, segments: int = 6, **kwargs) -> Axes:
        return polar_plot(
            ax, [i.evaluation.segments(segments) for i in self.image_cls], **kwargs
        )

    @cache
    def Global(self, offset: OffsetType = default_offset) -> UnitMeanStd:
        """calculate mean global relaxation time over all slices

        Args:
            offset (OffsetType, optional): endo- and epicardial offset as a tuple. Default is set in config.ini.

        Returns:
            UnitMeanStd: global relaxation time
        """
        weights, pixels = zip(*(
            image.evaluation._pixel_values(image.evaluation._offset(offset))
            for image in self.image_cls
        ))
        weights, pixels = np.concatenate(weights), np.concatenate(pixels)
        volume = self.image_cls.volume_by_phase(0, 'lv_myo')
        if not weights.any():
            return UnitMeanStd(nan, nan, 'ms', min=nan, max=nan, volume=UnitFloat(volume, 'ml'))
        mean = weighted_mean(pixels, weights)
        std = weighted_std(pixels, weights, mean)
        min = int(np.min(pixels))
        max = int(np.max(pixels))
        return UnitMeanStd(mean, std, 'ms', min=min, max=max, volume=UnitFloat(volume, 'ml'))

    @cache
    def AHA(self, offset: OffsetType = default_offset) -> dict[int, UnitMeanStd]:
        """calculates mean relaxation times in the 17-segment model of the American Heart
        Association (AHA). Values for segments from multiple slices (e.g. multiple basal slices)
        are calculated using an area-weighted aggregation over slice-level values.

        Args:
            offset (OffsetType, optional): endo- and epicardial offset as a tuple. Default is set in config.ini.

        Raises:
            ValueError: individual images must have a position relative to the z-axis of the stack.

        Returns:
            dict[int, UnitMeanStd]: mapping of AHA segment to mean relaxation time
        """
        segments = defaultdict(list)
        for image in self.image_cls:
            if not image.position:
                raise ValueError('Mapping image has no position.')
            match image.position:
                case 'basal':
                    [
                        segments[k].append(v)
                        for k, v in zip(
                            [1, 6, 5, 4, 3, 2],
                            image.evaluation.segments(6, offset)
                        ) if not v.is_nan
                    ]
                case 'midventricular':
                    [
                        segments[k].append(v)
                        for k, v in zip(
                            [7, 12, 11, 10, 9, 8],
                            image.evaluation.segments(6, offset)
                        ) if not v.is_nan
                    ]
                case 'apical':
                    [
                        segments[k].append(v)
                        for k, v in zip(
                            [13, 16, 15, 14],
                            image.evaluation.segments(4, offset)
                        ) if not v.is_nan
                    ]
                case 'apex':
                    if not (v := image.evaluation.slice(offset)).is_nan:
                        segments[17].append(v)
        result = {}
        for k, v in sorted(segments.items()):
            values = np.asarray([s.value for s in v])
            variances = np.asarray([s.std**2 for s in v])
            weights = np.asarray([s.area for s in v])
            mean = weighted_mean(values, weights)
            std = weighted_mean(variances, weights) ** 0.5
            result[k] = UnitMeanStd(mean, std, 'ms')
        return result


class LGEEvaluation:
    def __init__(self, image_cls: 'LGE') -> None:
        self.image_cls = image_cls
        self.plot = LGEPlot(self)

    @cached_property
    def FWHM(self) -> int:
        """return threshold by full width at half maximum from an enhancement reference region"""
        if ('lge_ref' not in self.image_cls.anno
            or self.image_cls.anno['lge_ref'].geom.is_empty):
            patient = self.image_cls.patient.PatientName
            logger.info(f'{patient}: No enhancement reference contour for threshold by FWHM')
            return -1
        image = self.image_cls.get_image()
        ref_weights = self.image_cls.anno['lge_ref'].to_weights(image.shape) # type: ignore
        maximum = np.max(image[ref_weights != 0])
        minimum = np.min(image[self.weights != 0])
        return math.ceil(minimum + 0.5 * (maximum - minimum))

    @cached_property
    def nSD(self) -> tuple[float, float]:
        """return mean and standard deviation from a remote region of healthy myocardium"""
        if ('myo_ref' not in self.image_cls.anno
            or self.image_cls.anno['myo_ref'].geom.is_empty):
            patient = self.image_cls.patient.PatientName
            logger.info(f'{patient}: No myocardium reference contour for threshold by nSD')
            return -1, 0
        image = self.image_cls.get_image()
        ref_weights = self.image_cls.anno['myo_ref'].to_weights(image.shape) # type: ignore
        rel_img = image[ref_weights != 0]
        weights = ref_weights[ref_weights != 0]
        mean = weighted_mean(rel_img, weights)
        std = weighted_std(rel_img, weights, mean)
        return mean, std

    @cached_property
    def weights(self) -> npt.NDArray:
        if 'lv_myo' not in self.image_cls.anno:
            return np.array([])  # For Plotting
        return self.image_cls.anno['lv_myo'].to_weights(self.image_cls.pixel_array.shape) # type: ignore

    def threshold(self, method: str) -> int:
        """calculate threshold for enhancement quantification

        Args:
            method (str): can be either FWHM (full width at half maximum)
                or nSD where n is the number of standard deviation from remote
                healthy myocardium

        Returns:
            int: threshold for voxel intensity
        """
        if method == 'FWHM':
            return self.FWHM
        if m := re.match(r'^(-?\d+(\.\d+)?)SD$', method):
            return int(round(self.nSD[0] + float(m.group(1)) * self.nSD[1], 0))
        logger.error(f'{self.image_cls.patient.PatientName}: No valid method {method}')
        return -1

    def _add_annotation(self, from_cont: str, threshold: int, name: str):
        if from_cont not in self.image_cls.anno or name in self.image_cls.anno: return
        weights = self.image_cls.anno[from_cont].to_weights(self.image_cls.pixel_array.shape)
        geoms = []
        for g, val in shapes(
            np.where((weights != 0) & (self.image_cls.get_image() >= threshold), 1, 0).astype(np.uint8),
            connectivity=8,
        ):
            if val == 1 and g['type'] == 'Polygon':
                geoms.append(geometry.shape(g))
            elif val:
                patient = self.image_cls.patient.PatientName
                logger.warning(f'{patient}: Strange geometry: {g["type"]}')
        geom = (
            intersection(
                self.image_cls.anno[from_cont].geom,
                MultiPolygon(geoms),
            ) if geoms else None
        )
        if geom and 'lge_ex' in self.image_cls.anno:
            geom -= self.image_cls.anno['lge_ex'].geom
        if geom and isinstance(geom, GeometryCollection):
            geoms = [g for g in geom.geoms if g.geom_type == 'Polygon']
            if geoms: geom = MultiPolygon(geoms) if len(geoms) > 1 else geoms[0]
        if not (geom and isinstance(geom, (Polygon, MultiPolygon))):
            patient = self.image_cls.patient.PatientName
            logger.info(f'{patient}: No pixel values above threshold {threshold} for {name}')
            geom = Polygon()
        self.image_cls.anno[name] = ThresholdAnnotation(geom, threshold)

    def _result(self, method: str) -> Scar:
        scar_area = self.image_cls.area_by_geom(f'_lge_{method}')
        myo_area = self.image_cls.area_by_geom('lv_myo')
        threshold = self.image_cls.anno[f'_lge_{method}'].threshold
        return Scar(scar_area / myo_area * 100, threshold)

    def enhancement(
        self, method: str = config['LGE']['Method'], threshold: int | None = None
    ) -> Scar:
        """calculate relative enhancement area 

        Args:
            method (str, optional): Quantification method. Can be either FWHM
                (full width at half maximum) or nSD where n is the number of standard
                deviation from remote healthy myocardium  Default is set in config.ini.
            threshold (int, optional): use optionally pre-calculated threshold.

        Returns:
            Scar: percentage of enhancement. Has 'threshold' attribute.
        """
        if 'lv_myo' not in self.image_cls.anno: return Scar(nan, -1)
        if f'_lge_{method}' in self.image_cls.anno: return self._result(method)
        if not threshold: threshold = self.threshold(method)
        if threshold == -1: return Scar(nan, -1)
        self._add_annotation('lv_myo', threshold, f'_lge_{method}')
        return self._result(method)


class FatEvaluation(LGEEvaluation):
    def __init__(self, image_cls: 'Fat'):
        self.image_cls = image_cls
        self.conts = {'heart': 'mat', 'epicard': 'eat', 'paracard': 'pat'}
        self.plot = FatPlot(self)

    @cached_property
    def weights(self) -> npt.NDArray:
        for cont in list(self.conts.keys())[::-1]:
            if cont not in self.image_cls.anno: continue
            return rasterize_weights(
                Polygon(self.image_cls.anno[cont].geom.exterior),
                self.image_cls.pixel_array.shape,
            )
        return np.array([])

    def _result(self, method: str) -> dict[str, UnitFloat]:
        return {
            target: UnitFloat(self.image_cls.area_by_geom(f'_{target}_{method}'), 'mm²')
            if cont in self.image_cls.anno else UnitFloat(nan, 'mm²')
            for cont, target in self.conts.items()
        }

    def enhancement(
        self, method: str, threshold: int | None = None
    ) -> tuple[int, dict[str, UnitFloat]]:
        if not any([cont in self.image_cls.anno for cont in self.conts.keys()]):
            return -1, {target: UnitFloat(nan, 'mm²') for target in self.conts.values()}
        for target in self.conts.values():
            if f'_{target}_{method}' in self.image_cls.anno:
                return self.image_cls.anno[f'_{target}_{method}'].threshold, self._result(method)
        if not threshold: threshold = self.threshold(method)
        if threshold == -1:
            return -1, {target: UnitFloat(nan, 'mm²') for target in self.conts.values()}
        for cont, target in self.conts.items():
            self._add_annotation(cont, threshold, f'_{target}_{method}')
        return threshold, self._result(method)


class LGEStackEvaluation:
    def __init__(self, image_cls: 'LGEStack'):
        self.image_cls = image_cls
        self.plot = LGEStackPlot(self)

    def enhancement(self, method: str = config['LGE']['Method']) -> ScarVolume:
        thresholds = [
            thr if (thr := image.evaluation.enhancement(method).threshold) != -1 else None
            for image in self.image_cls
        ]
        if not any(thresholds): return ScarVolume(nan, nan)
        for i, thr in enumerate(thresholds):
            if thr: continue  # else use threshold from nearest slice with suitable contours
            # stack is sorted from apex to base | fillvalue to prevent wrapping
            for n, p in zip_longest(
                thresholds[i + 1 :], reversed(thresholds[:i]), fillvalue=0
            ):
                if n: threshold = n  # prefer threshold from basal slice
                elif p: threshold = p
                else: continue
                self.image_cls[i].evaluation.enhancement(method, threshold)
                break
        myo_volume = self.image_cls.volume_by_phase(0, 'lv_myo')
        scar_volume = self.image_cls.volume_by_phase(0, f'_lge_{method}', interpolate_conts=False)
        return ScarVolume(scar_volume / myo_volume * 100, scar_volume)


class FatStackEvaluation:
    def __init__(self, image_cls: 'FatStack'):
        self.image_cls = image_cls
        self.plot = FatStackPlot(self)
        self.conts = ['mat', 'eat', 'pat']

    def enhancement(self, method: str) -> dict[str, UnitFloat]:
        thresholds = [
            thr if (thr := image.evaluation.enhancement(method)[0]) != -1 else None
            for image in self.image_cls
        ]
        if not any(thresholds):
            return {target: UnitFloat(nan, 'ml') for target in self.conts}
        for i, thr in enumerate(thresholds):
            if thr: continue  # else use threshold from nearest slice with suitable contours
            for n, p in zip_longest(
                thresholds[i + 1 :], reversed(thresholds[:i]), fillvalue=0
            ):  # stack is sorted from apex to base | fillvalue to prevent wrapping
                if n: threshold = n  # prefer threshold from basal slice
                elif p: threshold = p
                else: continue
                self.image_cls[i].evaluation.enhancement(method, threshold)
                break
        
        def get_volume(cont):
            return self.image_cls.volume_by_phase(0, cont, interpolate_conts=False)
        
        return {
            target: UnitFloat(get_volume(f'_{target}_{method}'), 'ml')
            for target in self.conts
        }
