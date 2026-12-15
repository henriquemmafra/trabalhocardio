import numpy as np
import numpy.typing as npt
from cardiometry import config
from typing import Callable


class WeightedEstimation:
    t = Callable[[npt.NDArray, npt.NDArray, float], npt.NDArray]

    @staticmethod
    def BIASED(img: npt.NDArray, weights: npt.NDArray, mu: float) -> np.floating:
        return np.average((img - mu) ** 2, weights=weights)

    @staticmethod
    def UNBIASED_RELIABILITY_WEIGHTS(
        img: npt.NDArray, weights: npt.NDArray, mu: float
    ) -> np.floating:
        return np.sum(weights * (img - mu) ** 2) / (
            np.sum(weights) - (np.sum(weights**2) / np.sum(weights))
        )

    @staticmethod
    def UNBIASED_FREQUENCY_WEIGHTS(
        img: npt.NDArray, weights: npt.NDArray, mu: float
    ) -> np.floating:
        return np.sum(weights * (img - mu) ** 2) / (np.sum(weights) - 1)


class BodySurfaceArea:
    t = Callable[[float, float], float]

    @staticmethod
    def DUBOIS(h: float, m: float) -> float:
        """Body Surface Area; h (float): size in meter; m (float): weight in kg"""
        return 0.007184 * (h * 100) ** 0.725 * m**0.425

    @staticmethod
    def GEHAN_GEORGE(h: float, m: float) -> float:
        """Body Surface Area; h (float): size in meter; m (float): weight in kg"""
        return 0.0235 * (h * 100) ** 0.42246 * m**0.51456

    @staticmethod
    def MOSTELLER(h: float, m: float) -> float:
        """Body Surface Area; h (float): size in meter; m (float): weight in kg"""
        return (1 / 60) * (h * 100) ** 0.5 * m**0.5


def weighted_mean(img: npt.NDArray, weights: npt.NDArray) -> float:
    return float(np.average(img, weights=weights))


def weighted_std(
    img: npt.NDArray,
    weights: npt.NDArray,
    mu: float | None = None,
    estimation: WeightedEstimation.t = getattr(
        WeightedEstimation, config['DEFAULT']['WeightedEstimation']
    ),
) -> float:
    mu = mu if mu is not None else weighted_mean(img, weights)
    return float(estimation(img, weights, mu) ** 0.5)
