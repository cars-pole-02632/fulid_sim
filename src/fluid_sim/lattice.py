"""D2Q9 lattice constants and helpers for the lattice Boltzmann method.

This module contains only the lattice definition and the functions that
convert between particle distributions and macroscopic quantities.

D2Q9格子定数および格子ボルツマン法用の補助関数。

このモジュールには、格子の定義と、
粒子分布と巨視的量との間を変換する関数のみが含まれています。
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]

# The nine directions of D2Q9:
# 0: rest, 1-4: axes, 5-8: diagonals.
D2Q9_VELOCITIES: Final[FloatArray] = np.array(
    [
        [0, 0],
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1],
    ],
    dtype=np.float64,
)

D2Q9_WEIGHTS: Final[FloatArray] = np.array(
    [
        4.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 36.0,
        1.0 / 36.0,
        1.0 / 36.0,
        1.0 / 36.0,
    ],
    dtype=np.float64,
)

# The direction reached by reversing each velocity.
D2Q9_OPPOSITE: Final[NDArray[np.intp]] = np.array(
    [0, 3, 4, 1, 2, 7, 8, 5, 6],
    dtype=np.intp,
)

# Short names are convenient in solver code.
C: Final[FloatArray] = D2Q9_VELOCITIES
W: Final[FloatArray] = D2Q9_WEIGHTS
OPPOSITE: Final[NDArray[np.intp]] = D2Q9_OPPOSITE

LATTICE_SPEED_OF_SOUND_SQUARED: Final[float] = 1.0 / 3.0


def _validate_velocity(velocity: object) -> FloatArray:
    velocity_array = np.asarray(velocity, dtype=np.float64)
    #velocity_arrayが正しい形かのチェック
    #格子（ny × nx のマス目）全体の速度なら：マス目が ny 行 × nx 列あり、「各マスに (vx, vy) の2成分が入っている」ので、形は (ny, nx, 2) になります。
    
    if velocity_array.ndim == 0:
        #ndimは配列の次元数を数える
        raise ValueError("velocity must have a final axis of length 2")
    if velocity_array.shape[-1] != 2:
        #shapeは行列の要素をタプルで返す仕組み
        #2dのみを入れる
        raise ValueError("velocity must have a final axis of length 2")
    if not np.all(np.isfinite(velocity_array)):
            #空欄や無限がないかのチェック
        raise ValueError("velocity must contain only finite values")
    return velocity_array


def equilibrium_distribution(
    density: float | NDArray[np.float64],
    velocity: float | NDArray[np.float64],
) -> FloatArray:
    """Return D2Q9 equilibrium particle distributions.

    ``velocity`` must have 2 components on its final axis.  Scalars and
    arrays of densities are accepted.  For example, a velocity of ``[0.1, 0]``
    returns shape ``(9,)`` and a velocity field shape ``(ny, nx, 2)`` returns
    shape ``(ny, nx, 9)``.
    """
    #「このマスでは、密度がこれで、流れがこの速さのとき、9方向の粒はこういう割合でいるのが"つり合った状態"だ」という9個の数を作る関数です
    #rhoは密度、velocityは速度ベクトル(vx, vy)の2成分を持つ配列
    
    rho = np.asarray(density, dtype=np.float64)
    u = _validate_velocity(velocity)

    if not np.all(np.isfinite(rho)):
        raise ValueError("density must contain only finite values")

    if rho.ndim > 0 and rho.shape != u.shape[:-1]:
        raise ValueError("density shape must match velocity shape without the component axis")

    cu = u @ D2Q9_VELOCITIES.T
    u_squared = np.sum(u * u, axis=-1)
    result = rho[..., np.newaxis] * D2Q9_WEIGHTS * (
        1.0
        + cu / LATTICE_SPEED_OF_SOUND_SQUARED
        + 0.5 * cu * cu / (LATTICE_SPEED_OF_SOUND_SQUARED**2)
        - 0.5 * u_squared[..., np.newaxis] / LATTICE_SPEED_OF_SOUND_SQUARED
    )

    if not np.all(np.isfinite(result)):
        raise ValueError("equilibrium distribution contains NaN or infinity")
    return result


def equilibrium(
    density: float | NDArray[np.float64],
    velocity: float | NDArray[np.float64],
) -> FloatArray:
    """Short alias for :func:`equilibrium_distribution`."""

    return equilibrium_distribution(density, velocity)


def macroscopic_values(distributions: NDArray[np.float64]) -> tuple[FloatArray, FloatArray]:
    """Calculate density and velocity from D2Q9 distributions."""

    f = np.asarray(distributions, dtype=np.float64)
    if f.ndim == 0 or f.shape[-1] != D2Q9_VELOCITIES.shape[0]:
        raise ValueError("distributions must have 9 components on the final axis")
    if not np.all(np.isfinite(f)):
        raise ValueError("distributions must contain only finite values")

    density = np.sum(f, axis=-1)
    momentum = f @ D2Q9_VELOCITIES

    if np.any(density <= 0):
        raise ValueError("density must be positive")

    velocity = momentum / density[..., np.newaxis]
    return density, velocity


def moments(distributions: NDArray[np.float64]) -> tuple[FloatArray, FloatArray]:
    """Short alias for :func:`macroscopic_values`."""

    return macroscopic_values(distributions)

