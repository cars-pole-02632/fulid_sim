"""D2Q9 BGK流体計算の基本関数。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from fluid_sim.lattice import D2Q9_VELOCITIES, equilibrium_distribution, macroscopic_values


FloatArray = NDArray[np.float64]


def relaxation_time(speed: float, diameter: float, reynolds: float) -> float:
    """流速・直径・レイノルズ数から緩和時間を計算する。"""
    try:
        speed_value, diameter_value, reynolds_value = (
            float(speed),
            float(diameter),
            float(reynolds),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("speed, diameter, and reynolds must be finite positive numbers") from exc

    values = (speed_value, diameter_value, reynolds_value)
    if not all(np.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("speed, diameter, and reynolds must be finite positive numbers")

    tau = 3.0 * speed_value * diameter_value / reynolds_value + 0.5
    if not np.isfinite(tau):
        raise ValueError("calculated tau must be finite")
    return tau


def initial_distribution(
    ny: int,
    nx: int,
    velocity: NDArray[np.float64],
    density: float = 1.0,
) -> FloatArray:
    """一様な流れのつり合い分布を作る。"""
    if (
        isinstance(ny, (bool, np.bool_))
        or isinstance(nx, (bool, np.bool_))
        or not isinstance(ny, (int, np.integer))
        or not isinstance(nx, (int, np.integer))
        or ny <= 0
        or nx <= 0
    ):
        raise ValueError("ny and nx must be positive integers")

    try:
        velocity_array = np.asarray(velocity, dtype=np.float64)
        density_value = float(density)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("velocity and density must be finite numeric values") from exc

    if velocity_array.shape != (2,) or not np.all(np.isfinite(velocity_array)):
        raise ValueError("velocity must be a finite vector with shape (2,)")
    if not np.isfinite(density_value) or density_value <= 0.0:
        raise ValueError("density must be finite and positive")

    velocity_field = np.broadcast_to(velocity_array, (ny, nx, 2))
    return equilibrium_distribution(density_value, velocity_field)


def collide(f: NDArray[np.float64], tau: float) -> FloatArray:
    """全セルにBGK衝突を適用し、新しい分布関数を返す。"""
    try:
        tau_value = float(tau)
        distributions = np.asarray(f, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("f and tau must contain valid numeric values") from exc

    if not np.isfinite(tau_value) or tau_value <= 0.5:
        raise ValueError("tau must be finite and greater than 0.5")
    if distributions.ndim != 3 or distributions.shape[-1] != 9:
        raise ValueError("f must have shape (ny, nx, 9)")

    density, velocity = macroscopic_values(distributions)
    equilibrium = equilibrium_distribution(density, velocity)
    return distributions + (equilibrium - distributions) / tau_value

def stream(f: NDArray[np.float64]) -> FloatArray:
    """stream() の目的は、粒を隣のマスへ動かして、流れを前へ進めることです。
    distributions は (行数, 列数, 9方向) の配列で、9方向の粒の分布関数を表します。
    移動したdistributionsを出力する"""
    
    distributions = np.copy(np.asarray(f, dtype=np.float64))
    if distributions.ndim != 3 or distributions.shape[-1] != 9:
        raise ValueError("f must have shape (ny, nx, 9)")
    
    else:
        for i in range(9):
            C = D2Q9_VELOCITIES[i]
               
            distributions[..., i] = np.roll(distributions[:,:, i], shift=(int(C[1]), int(C[0])), axis=(0, 1))
        return distributions
 
if __name__ == "__main__":
    # test code for stream
    f = np.zeros((5, 7, 9))
    f[2, 3, :] = 1          # 中央に9方向の粒を置く
    g = stream(f)
    print(g[2, 3, :])# 中央のセルの粒の数を表示

    assert g[2, 4, 1] == 1
    assert g[3, 3, 2] == 1
    assert g[1, 2, 7] == 1
    assert g.sum() == 9
    assert f[2, 3, 1] == 1    
