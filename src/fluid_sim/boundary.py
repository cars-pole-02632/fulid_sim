"""Boundary conditions for the lattice Boltzmann method."""

import numpy as np
from numpy.typing import NDArray

from fluid_sim.lattice import D2Q9_OPPOSITE, D2Q9_VELOCITIES, equilibrium_distribution,macroscopic_values,C




"""velocity:速度
    density:密度
    f:分布関数
    mask:固体セルを示すマスク
    distribution:分布
    """

#len(a.shape) == a.ndimが成立する


def make_cylinder_mask(
    ny: int,
    nx: int,
    cx: float,
    cy: float,
    r: float,
) -> NDArray[np.bool_]:
    """Create a Boolean mask for a cylinder centered at ``(cx, cy)``."""
    y, x = np.ogrid[:ny, :nx]
    return (x - cx) ** 2 + (y - cy) ** 2 <= r**2


#def bounce_backがあることで流れ内の固体境界条件を実装することができます。bounce_back関数は、流体の分布関数fと、固体セルを示すマスクmaskを受け取り、固体セルにおける粒子の方向を反転させた新しい分布関数を返します。
def bounce_back(
    f: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Reverse particle directions at solid cells without modifying the input."""
    distributions = np.asarray(f)
    if distributions.ndim < 2 or distributions.shape[-1] != len(D2Q9_VELOCITIES):
        raise ValueError("f must have 9 components on the final axis")

    solid_mask = np.asarray(mask, dtype=bool)
    if solid_mask.shape != distributions.shape[:-1]:
        raise ValueError("mask shape must match the distribution grid")

    result = distributions.copy()
    result[solid_mask] = distributions[solid_mask][..., D2Q9_OPPOSITE]
    return result




def apply_inlet(
    f: NDArray[np.float64],
    velocity: NDArray[np.float64],
    density: float = 1.0,
) -> NDArray[np.float64]:
    """左端の列に、指定した速度と密度の流れを設定してコピーを返す。

    ``f`` は (行数, 列数, 9方向) の配列、``velocity`` は
    格子単位での速度 ``[ux, uy]``。速度は小さな値（例: ``[0.05, 0]``)
    にしてください。元の ``f`` は変更しません。
    """
    distributions = np.asarray(f,dtype=np.float64)   
    if distributions.ndim != 3 or distributions.shape[-1] != len(D2Q9_VELOCITIES):
        raise ValueError("f must have shape (ny, nx, 9)")

    inlet_velocity = np.asarray(velocity, dtype=np.float64)
    if inlet_velocity.shape != (2,):
        raise ValueError("velocity must have shape (2,) as [ux, uy]")

    inlet_distributions = equilibrium_distribution(density, inlet_velocity)
    result = distributions.copy()
    result[:, 0, :] = inlet_distributions
    return result
    
def apply_outlet(
    f: NDArray[np.float64],
) -> NDArray[np.float64]:
    """右端の列に、その一つ手前の列の値をコピーして返す。

    これにより、流れが右端から自然に出ていく簡易的な出口境界を作ります。
    ``f`` は (行数, 列数, 9方向) の配列で、列数は2以上が必要です。
    元の ``f`` は変更しません。
    """
    distributions = np.asarray(f, dtype=np.float64)
    if distributions.ndim != 3 or distributions.shape[-1] != len(D2Q9_VELOCITIES):
        raise ValueError("f must have shape (ny, nx, 9)")
    if distributions.shape[1] < 2:
        raise ValueError("f must have at least 2 columns")

    result = distributions.copy()
    result[:, -1, :] = distributions[:, -2, :]
    return result

if __name__ == "__main__":
    # test code for apply_inlet
    f = np.random.rand(50, 100, 9)  # 50行100列の格子で、9方向の分布関数をランダムに生成
    f_before = f.copy()
    out = apply_inlet(f, velocity=[0.05, 0.0])
    rho, u = macroscopic_values(out[:, 0, :])
    print(rho[:3], u[:3])
    print(np.array_equal(out[:, 1:, :], f[:, 1:, :]))
    print(np.array_equal(f, f_before))

    # test code for apply_outlet
    f = np.random.rand(50, 100, 9)  # 50行100列の格子で、9方向の分布関数をランダムに生成
    f_before = f.copy()
    out = apply_outlet(f)
    print(np.array_equal(out[:, -1, :], f[:, -2, :]))
    print(np.array_equal(out[:, :-1, :], f[:, :-1, :]))
    print(np.array_equal(f, f_before))

