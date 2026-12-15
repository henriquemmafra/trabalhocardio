import traceback
from shapely import (
    Geometry, Polygon, MultiPolygon, GeometryCollection,
    hausdorff_distance,
)
from functools import wraps
from math import nan
from typing import Callable, TypeVar, ParamSpec
from cardiometry import logger
from cardiometry.types import UnitFloat
from cardiometry.utils.geometry import scale


P = ParamSpec('P')
R = TypeVar('R')
G = TypeVar('G', Polygon, MultiPolygon, GeometryCollection)


def metric(default: R) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return func(*args, **kwargs)
            except Exception:
                logger.error(f'Error in {func.__name__}, {traceback.format_exc()}')
                return default

        return wrapper

    return decorator


@metric(default=UnitFloat(nan, '%'))
def DSC(geom1: G, geom2: G) -> UnitFloat:
    if geom1.is_empty and geom2.is_empty:
        return UnitFloat(100.0, '%')
    dsc = 2 * geom1.intersection(geom2).area / (geom1.area + geom2.area)
    return UnitFloat(dsc * 100, '%')


@metric(default=UnitFloat(nan, 'mm'))
def Hd(geom1: Geometry, geom2: Geometry, pixel_size: tuple[float, float]) -> UnitFloat:
    geom1, geom2 = scale(pixel_size, geom1, geom2)
    return UnitFloat(hausdorff_distance(geom1, geom2), 'mm') # type: ignore


@metric(default=UnitFloat(nan, 'mm²'))
def area_diff(geom1: G, geom2: G, pixel_size: tuple[float, float]) -> UnitFloat:
    geom1, geom2 = scale(pixel_size, geom1, geom2)
    return UnitFloat(geom1.area - geom2.area, 'mm²')
