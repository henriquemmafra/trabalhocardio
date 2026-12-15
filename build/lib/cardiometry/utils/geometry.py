import math
import numpy as np
import numpy.typing as npt
from rasterio.features import rasterize
from shapely import (
    Geometry, GeometryCollection, Polygon, MultiPolygon, Point, MultiPoint, LineString,
    box, minimum_bounding_radius, convex_hull, make_valid, unary_union,
    affinity, ops
)
from cardiometry import logger
from cardiometry.types import UnitFloat
from typing import TYPE_CHECKING, Sequence, TypeVar, cast
if TYPE_CHECKING: from cardiometry.image import IT


G = TypeVar('G', bound=Geometry)
def scale(pixel_size: tuple[float, float], *geoms: G) -> tuple[G, ...]:
    return tuple(
        affinity.scale(geom, *pixel_size, origin=(0, 0))
        for geom in geoms
    )


def rasterize_weights(
        geom: Polygon | MultiPolygon, shape: tuple[int, ...]
    ) -> npt.NDArray:
    """partial pixel rasterization using rasterio.features.rasterize and shapely.intersection
    
    Args:
        geom (Polygon | MultiPolygon):
        shape (tuple): image shape (rows, cols)
    
    Returns:
        numpy.ndarray: 2D-Array of input shape with pixel weights
    """
    if geom.is_empty: return np.zeros(shape)
    if isinstance(geom, Polygon):
        rings = [geom.exterior, *geom.interiors]
    elif isinstance(geom, MultiPolygon):
        rings = [ring for polygon in geom.geoms
                 for ring in (polygon.exterior, *polygon.interiors)]

    # rasterio all_touched might include additional wrong pixels at the border
    alltouched = rasterize([geom], shape, all_touched=True)
    # same wrong pixels will be included here
    borders = rasterize(rings, shape, all_touched=True)
    # calculating the intersection for all border pixels saves us from the bug
    weights = alltouched.astype(np.float32, copy=False)

    for row, col in zip(*np.where(borders == 1)):
        cell = box(col, row+1, col+1, row).intersection(geom) #, grid_size=1/16)
        weights[row, col] = cell.area
    
    return weights


def midpoint(p1: Point, p2: Point) -> Point:
    return Point((p1.x+p2.x)/2, (p1.y+p2.y)/2)


def angle_between_points(p1: Point, p2: Point) -> float:
    return math.atan2(p2.y-p1.y, p2.x-p1.x)


T = TypeVar('T')
def sample_evenly(lst: list[T], max_samples: int = 100) -> list[T]:
    if (n := len(lst)) <= max_samples: return lst
    indices = np.linspace(0, n-1, max_samples, dtype=int)
    return [lst[i] for i in indices]


def relative_erosion(
        poly: Polygon, offset_endo: float, offset_epi: float,
        centr: Point | None = None
    ) -> Polygon:
    """offset applied relatively to local segments of a polygon.
    The number of segments is determined by the number of exterior points.

    Args:
        poly (Polygon): input polygon
        offset_endo (float): 0.05 would shrink a ring-like polygon by 5 % from the endocardium. 
        offset_epi (float): 0.2 would shrink a ring-like polygon by 20 % from the epicardium. 
        centr (Point, optional): centroid. Defaults to the centroid of the polygons' convex hull.

    Returns:
        Polygon: polygon with negative relative buffer / offset
    """
    if not offset_endo and not offset_epi: return poly
    epicard, endocard = [], []
    centr = centr if centr is not None else convex_hull(poly).centroid
    for p in sample_evenly(list(poly.exterior.coords), 100):
        # draw line from centroid to each point of epicardium and get intersection with myocardium
        diam = LineString([centr, p]).intersection(poly)
        # discard multilinestring and geometrycollection on purpose to improve accuracy
        if isinstance(diam, LineString):
            endocard.append(diam.interpolate(offset_endo * diam.length))
            epicard.append(diam.interpolate(-offset_epi * diam.length))
        elif isinstance(diam, Point):
            epicard.append(diam.coords[0])
    sec = Polygon(epicard, [endocard])
    if not sec.is_valid: sec = sec.buffer(0)
    sec = poly.intersection(sec) # return intersection with initial geometry
    if not isinstance(sec, Polygon): raise ValueError('Relative erosion failed')
    return sec


def max_wall_thickness(
        poly: Polygon,
        pixel_size: tuple[float, float],
        centr: Point,
        segments: int = 1,
        ref: Point | None = None
    ) -> list[UnitFloat]:
    if ref is None and segments > 1: raise ValueError('Please provide reference point for segments')
    max_thickness = [0.0] * segments
    poly = scale(pixel_size, poly)[0]
    centr = scale(pixel_size, centr)[0]
    if segments > 1 and ref:
        start_angle = angle_between_points(centr, scale(pixel_size, ref)[0])
        theta = 2*math.pi / segments
    for p in sample_evenly(list(poly.exterior.coords), 100):
        if segments > 1:
            angle = angle_between_points(centr, Point(p)) - start_angle
            angle = (angle + 2 * math.pi) % (2 * math.pi)
            segment_index = int(angle // theta)
        else:
            segment_index = 0
        diam = LineString([centr, p]).intersection(poly)
        if isinstance(diam, LineString):
            if diam.length > max_thickness[segment_index]:
                max_thickness[segment_index] = diam.length
    return [UnitFloat(v, 'mm') for v in max_thickness]


def polygon_segments(poly: Polygon, n: int, ref: Point, centr: Point | None) -> list[Polygon]:
    """split polyon into n segments (counted clockwise)

    Args:
        poly (Polygon): polygon
        n (int): number of segments
        centr (Point): centroid of hole
        ref (Point): reference point

    Returns:
        list[Polygon]: _description_
    """
    if n == 0 or n == 1: return [poly]
    if centr is None: centr = convex_hull(poly).centroid
    radius = int(minimum_bounding_radius(poly) * 2)
    start_angle = angle_between_points(centr, ref)
    points = []
    for i in range(n):
        theta = (360.0 / n) * i
        x = centr.x + radius * math.cos(start_angle + math.radians(theta))
        y = centr.y + radius * math.sin(start_angle + math.radians(theta))
        points.append((x, y))
    if n == 2: return list(ops.split(poly, LineString(points)).geoms) # type: ignore
    segs = []
    for i, p in enumerate(points):
        i = i + 1 if i + 1 < n else 0
        seg = Polygon([p, centr.coords[0], points[i], p])
        seg = seg.intersection(poly)
        segs.append(seg)
    return segs


def cross_ref(
        src_img: 'IT', points: list[tuple[float, float]], dst_img: 'IT'
    ) -> npt.NDArray:
    """calculate the slice location (position along the z-axis)
    in the destination image for a set of given points in the source image

    Args:
        points (list[tuple]): list of 2D points (x, y) in the source image plane
        src_img (Image): source image
        dst_img (Image): destination image

    Returns:
        numpy.ndarray: position(s) along the z-axis of the destination image 
    """
    # cartesian (world) coordinates for the given source image points
    rcs = src_img.to_world(points)
    # position along the normal vector direction
    return np.dot(rcs, dst_img.Normal)


def positions_by_lax_reference(images: Sequence['IT'], ref: 'IT') -> list[float]:
    if 'lv_extent' in ref.anno:
        p1, p2, apex = ref.anno['lv_extent'].geom.geoms
        base = midpoint(p1, p2)
    elif 'lv_lax_endo' in ref.anno:
        p1 = Point(ref.anno['lv_lax_endo'].geom.coords[0])
        p2 = Point(ref.anno['lv_lax_endo'].geom.coords[-1])
        base = midpoint(p1, p2)
        apex = Point(max(
            ref.anno['lv_lax_endo'].geom.coords,
            key=lambda p: base.distance(Point(p))
        ))
    else:
        raise ValueError('Cannot set map position without suitable LV LAX contours')
    # order of points is important: apex –> base
    extent = cross_ref(ref, [apex.coords[0], base.coords[0]], images[0]) # type: ignore
    # return percentual position along reference
    return [
        (image.SliceLocation-extent[0]) / (extent[1]-extent[0])
        for image in images
    ]


def is_cw(cont: list) -> bool:
    if cont[0] == cont[-1]: cont = cont[:-1]
    b = min(cont, key=lambda p: (p[0], p[1])) # find smallest x with smallest y
    i = cont.index(b)
    a = cont[i-1] if i > 0 else cont[-1]
    c = cont[i+1] if (i+1) < len(cont) else cont[0]
    clockwise = ((b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1])) < 0
    return clockwise


def close_contour(open_cont: LineString, cont: Polygon | LineString, convex: bool = True) -> Polygon:
    if isinstance(cont, Polygon): cont = cont.exterior
    if is_cw(cont.coords[:]) == convex: cont = cont.reverse()
    if is_cw(open_cont.coords[:]): open_cont = open_cont.reverse()
    mp = MultiPoint(cont.coords) # type: ignore
    p_start = Point(open_cont.coords[0])
    p_end = Point(open_cont.coords[-1])
    idx_start = cont.coords[:].index(ops.nearest_points(mp, p_end)[0].coords[0])
    idx_end = cont.coords[:].index(ops.nearest_points(mp, p_start)[0].coords[0])
    path = cont.coords[idx_start:idx_end] if idx_end > idx_start else cont.coords[idx_start:] + cont.coords[:idx_end]
    closed_coords = open_cont.coords[:] + path + open_cont.coords[0:1]
    return Polygon(closed_coords)


def fix_multipolygon(ic: MultiPolygon) -> MultiPolygon:
    geoms = []
    for geom in ic.geoms:
        if geom.is_valid:
            geoms.append(geom)
        else:
            geom = fix_polygon(geom, True)
            if isinstance(geom, MultiPolygon): geoms.extend(geom.geoms)
            else: geoms.append(geom)
    mp = MultiPolygon(geoms)
    if not mp.is_valid:
        mp = cast(MultiPolygon, unary_union(mp))
    if mp.is_valid: return mp
    logger.error('Unable to fix invalid MultiPolygon')
    return ic


def fix_polygon(ic: Polygon, allow_multi: bool = True) -> Polygon | MultiPolygon:
    geoms = []
    
    ## ZERO-BUFFER
    geom = ic.buffer(0)
    if not allow_multi and isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)
    if geom.is_valid and isinstance(geom, (Polygon, MultiPolygon)):
        if geom.area == ic.area: return geom
        geoms.append(geom)
    
    ## SHAPELY MAKE VALID
    geom = make_valid(ic, method='structure')
    if isinstance(geom, GeometryCollection):
        geom = next((g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon))))
    trueArea = geom.area if isinstance(geom, MultiPolygon) else ic.area
    if not allow_multi and isinstance(geom, MultiPolygon):
        geom2 = geom.buffer(0.01)
        if geom2.is_valid and isinstance(geom2, Polygon):
            geoms.append(geom2)
        geom = max(geom.geoms, key=lambda g: g.area)
    if geom.is_valid and isinstance(geom, (Polygon, MultiPolygon)):
        if geom.area == trueArea: return geom
        geoms.append(geom)
        
    geom = ic.buffer(0.01)
    if not allow_multi and isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)
    if geom.is_valid and isinstance(geom, (Polygon, MultiPolygon)):
        geoms.append(geom)
    
    if geoms:
        geom = min(geoms, key=lambda g: abs(g.area - trueArea))
        if (diff := abs(geom.area - trueArea)) > 0:
            logger.warning(f'Fix for invalid Polygon with area difference of {diff}')
        return geom
    logger.error('Unable to fix invalid Polygon')
    return ic
