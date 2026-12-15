import json
import numpy.typing as npt
from collections.abc import MutableMapping
from dataclasses import dataclass, fields
from shapely import Geometry, Polygon, Point, LineString, MultiPolygon, MultiPoint, GeometryCollection, orient_polygons
from shapely.geometry import shape, mapping
from rasterio.features import rasterize
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.collections import LineCollection
from cardiometry import config, logger
from cardiometry.utils.colors import anno_colors
from cardiometry.utils.geometry import rasterize_weights, midpoint, close_contour, fix_polygon, fix_multipolygon
from typing import (
    TypedDict, Generic, TypeVar, Iterator, Any,
    get_type_hints, get_origin, get_args, cast
)
from typing_extensions import Self
from matplotlib.axes import Axes


lw = float(config['DEFAULT']['LineWidth'])
G = TypeVar('G', bound=Geometry)


@dataclass
class Annotation(Generic[G]):
    geom: G

    @classmethod
    def from_json(cls: type[Self], d: dict[str, Any]) -> Self:
        """create a annotation from a GeoJSON dictionary"""
        d = {f.name: shape(d[f.name]) if f.name in ['geom', 'valve_tip'] else d[f.name]
             for f in fields(cls) if f.name in d}
        return cls(**d)
    
    def to_json(self) -> dict[str, Any]:
        """export annotation to a GeoJSON-compatible dictionary"""
        return {k: mapping(v) if isinstance(v, Geometry) else v # type: ignore
                for k, v in self.__dict__.items()}
    
    def plot(self, ax: Axes, **kwargs) -> None:
        """plot annotation on a matplotlib (sub-)plot"""
        if isinstance(self.geom, Polygon):
            ax.plot(
                *self.geom.exterior.coords.xy,
                **kwargs
            )
        elif isinstance(self.geom, LineString):
            ax.plot(
                *self.geom.coords.xy,
                **kwargs
            )
        elif isinstance(self.geom, Point):
            ax.scatter(
                *self.geom.xy,
                marker='x', s=15, **kwargs
            )
        elif isinstance(self.geom, (MultiPolygon, GeometryCollection)):
            ax.plot(
                *[xy for p in self.geom.geoms
                  for xy in p.exterior.coords.xy],
                **kwargs
            )
        elif isinstance(self.geom, MultiPoint):
            ax.scatter(
                [p.x for p in self.geom.geoms],
                [p.y for p in self.geom.geoms],
                marker='.', s=25, **kwargs
            )
    
    def fix_invalid(self, allow_multi: bool = False) -> Self:
        """try to fix invalid geometries (e.g., self-intersecting polygons)
        with minimal area difference"""
        if self.geom.is_valid: return self # type: ignore
        if isinstance(self.geom, Polygon):
            self.geom = fix_polygon(self.geom, allow_multi)
        elif isinstance(self.geom, MultiPolygon):
            self.geom = fix_multipolygon(self.geom)
        else:
            logger.error(f'Cannot fix invalid {type(self.geom)}')
        return self
    
    def to_weights(self, shape: tuple[float, float]) -> npt.NDArray:
        """partial-pixel rasterization"""
        return rasterize_weights(self.geom, shape)


@dataclass
class LAXAnnotation(Annotation[LineString]):
    valve_tip: Point = Point()

    def __post_init__(self):
        assert isinstance(self.geom, LineString),\
            f'geom {type(self.geom)} should be LineString'
        assert isinstance(self.valve_tip, Point),\
            f'valve_tip {type(self.valve_tip)} should be Point'

    def plot(self, ax: Axes, **kwargs) -> None:
        p1, p2 = self.geom.coords[0], self.geom.coords[-1]
        if self.valve_tip:
            ax.plot(
                [p1[0], self.valve_tip.x, p2[0]],
                [p1[1], self.valve_tip.y, p2[1]],
                ls='--', **kwargs
            )
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], ls='--', **kwargs)
        super().plot(ax, **kwargs)


@dataclass
class ThresholdAnnotation(Annotation[Polygon | MultiPolygon]):
    threshold: float

    def plot(self, ax: Axes, lw: float = lw, color: str = 'w', **kwargs) -> None:
        if self.geom.is_empty: return
        if isinstance(self.geom, Polygon):
            ax.add_patch(patch(self.geom, color, **kwargs))
        elif isinstance(self.geom, MultiPolygon):
            for poly in self.geom.geoms:
                ax.add_patch(patch(poly, color, **kwargs))
        super().plot(ax, c=color, lw=lw, **kwargs)


class Annotations(TypedDict, total=False):
    lv_endo: Annotation[Polygon]
    rv_endo: Annotation[Polygon]
    lv_epi: Annotation[Polygon | LineString]
    rv_epi: Annotation[LineString]
    lv_myo: Annotation[Polygon]
    rv_myo: Annotation[Polygon]
    lv_pamu: Annotation[Polygon | MultiPolygon]
    rv_pamu: Annotation[Polygon | MultiPolygon]
    lge_ref: Annotation[Polygon]
    myo_ref: Annotation[Polygon]
    lge_ex: Annotation[Polygon | MultiPolygon]
    sax_ref: Annotation[Point]
    lv_lax_endo: LAXAnnotation
    rv_lax_endo: LAXAnnotation
    lv_lax_epi: Annotation[LineString]
    rv_lax_epi: Annotation[LineString]
    lv_lax_myo: Annotation[Polygon]
    rv_lax_myo: Annotation[Polygon]
    la: LAXAnnotation
    ra: LAXAnnotation
    lv_extent: Annotation[MultiPoint]
    rv_extent: Annotation[MultiPoint]
    la_extent: Annotation[MultiPoint]
    ra_extent: Annotation[MultiPoint]
    heart: Annotation[Polygon]
    epicard: Annotation[Polygon]
    paracard: Annotation[Polygon]
    segments: Annotation[GeometryCollection]


class ImageAnnotation(MutableMapping[str, Annotation]):
    _type_map: dict[str, tuple[type, tuple[type, ...]]] = {
        k: (get_origin(v) or v, get_args(v))
        for k, v in get_type_hints(Annotations).items()
    }

    def __init__(self, **kwargs) -> None:
        self._store = dict()
        for k, v in kwargs.items():
            self[k] = v

    def __getitem__(self, key: str) -> Annotation:
        return self._store[key]

    def __setitem__(self, key: str, value: Annotation) -> None:
        base, args = self._type_map.get(key, (Annotation, ()))
        assert isinstance(value, base),\
            f'{key} of type {type(value)} should be {base}'
        if args: assert isinstance(value.geom, args),\
            f'{type(value.geom)} for {key} should be {args}'
        value.fix_invalid(allow_multi='MultiPolygon' in str(args) if args else True)
        self._store[key] = value

    def __delitem__(self, key: str) -> None:
        del self._store[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._store)

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self._store})'
    
    def add_myo(self) -> Self:
        """create myocardial annotations from epicardial and endocardial segmentations"""
        for c in ['lv', 'rv', 'lv_lax', 'rv_lax']:
            if f'{c}_epi' not in self: continue
            if f'{c}_myo' in self:
                logger.warning(f'{c}_myo is already in ImageAnnotation and will be overwritten')
            self[f'{c}_myo'] = make_myo(
                self[f'{c}_epi'], self[f'{c}_endo'] if f'{c}_endo' in self else None
            )
        return self

    @classmethod
    def from_json(cls: type[Self], path: str) -> Self:
        with open(path, 'r') as f:
            d = json.load(f)
        return cls(**{k: cls._type_map.get(k, (Annotation, ()))[0].from_json(v)
                      for k, v in d.items()})
    
    def to_json(self, path: str) -> None:
        d = {k: v.to_json() for k, v in self.items()}
        with open(path, 'wt') as f:
            json.dump(d, f)
    
    def plot(self, ax: Axes, lw: float = lw) -> None:
        for k, v in self.items():
            if not v or k.startswith('_'): continue
            if k.endswith('_myo') and f'{k[:-4]}_endo' in self and f'{k[:-4]}_epi' in self:
                continue
            v.plot(ax, c=anno_colors.get(k, 'w'), lw=lw)
            if k.endswith('_extent') and isinstance(v.geom, MultiPoint):
                p1, p2, p3 = v.geom.geoms
                p_center = midpoint(p1, p2)
                ax.add_collection(LineCollection(
                    [[p1.coords[0], p2.coords[0]], [p_center.coords[0], p3.coords[0]]],
                    colors=anno_colors.get(k, 'w'), linewidths=lw, linestyles='--'
                ))
    
    def to_mask(self, shape: tuple[float, float], values: dict[str, int]) -> npt.NDArray:
        return rasterize(
            [(self[k].geom, v) for k, v in values.items() if k in self],
            shape
        )


def preprocess_fat_anno(anno: ImageAnnotation) -> ImageAnnotation:
    if 'lv_endo' in anno: anno['heart'] = anno.pop('lv_endo')
    if 'lv_myo' in anno: anno['epicard'] = anno.pop('lv_myo')
    if 'freeDrawRoiContour' in anno:
        geom = Polygon(anno.pop('freeDrawRoiContour').geom.exterior,
                       [anno['epicard'].geom.exterior])
        anno['paracard'] = Annotation(geom)
    if 'lv_epi' in anno: del anno['lv_epi']
    return anno


def patch(poly: Polygon, color: str, **kwargs) -> PathPatch:
    kwargs = {'alpha': 0.2, 'zorder': 1} | kwargs
    return PathPatch(
        Path.make_compound_path(
            Path(list(poly.exterior.coords)),
            *[Path(list(r.coords)) for r in poly.interiors],
        ), fc=color, lw=0, ec=None, **kwargs
    )

def make_myo(
        epi: Annotation[LineString | Polygon], endo: Annotation[Polygon] | None = None
    ) -> Annotation[Polygon]:
    if isinstance(epi.geom, Polygon) and endo and isinstance(endo.geom, Polygon):
        poly = orient_polygons(Polygon(epi.geom.exterior, [endo.geom.exterior]))
        return Annotation(cast(Polygon, poly))
    elif isinstance(epi.geom, LineString) and endo:
        return Annotation(close_contour(epi.geom, endo.geom, convex=False))
    elif isinstance(epi.geom, LineString):
        return Annotation(Polygon(epi.geom.coords[:] + epi.geom.coords[0:1]))
    return epi # type: ignore
