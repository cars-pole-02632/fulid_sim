

import numpy as np
import json
from dataclasses import dataclass,asdict
from collections.abc import Iterator

from fluid_sim.boundary import apply_inlet, apply_outlet, bounce_back, make_cylinder_mask
from fluid_sim.lattice import equilibrium_distribution, macroscopic_values
from fluid_sim.physics import collide, relaxation_time, stream


@dataclass
class SolverConfig:
    ny: int=200
    nx: int=400
    diameter: float=20
    speed: float=0.1
    steps:int=20000
    reynolds: float=100
    save_every:int=100
    
def save_config(config,path):
    """SolverConfigをJSON形式で保存する。"""    
    with open(path, 'w', encoding="utf-8") as f:
        json.dump(asdict(config), f,indent=2)
        
def load_config(path):
    """JSON形式のSolverConfigを読み込む。
    jsonをpythonのdictに変換してからSolverConfigに変換する。
    **を使うとdictのキーを引数名として、値を引数の値として渡すことができる。"""
    
    with open(path, 'r', encoding="utf-8") as f:
        data = json.load(f)
    return SolverConfig(**data)


def make_initial(ny: int, nx: int, speed: float) -> np.ndarray:
    """乱れを少し加えた一様流のつり合い分布を作る。"""
    x = np.arange(nx, dtype=np.float64)
    velocity = np.empty((ny, nx, 2), dtype=np.float64)
    velocity[..., 0] = speed
    velocity[..., 1] = 0.01 * speed * np.sin(2.0 * np.pi * x / nx)

    density = np.ones((ny, nx), dtype=np.float64)
    return equilibrium_distribution(density, velocity)


def step(
    f: np.ndarray,
    tau: float,
    mask: np.ndarray,
    inlet_velocity: np.ndarray,
) -> np.ndarray:
    """境界、衝突、固体での反射、移動の順に1歩進める。
    def run()の中で、step()を呼び出すことで、計算を進めることができます。
    1回ごとにstep関数を呼び出しながら、途中の結果をyieldで返すことで、描画側に少しずつ渡すことができます。"""
    # 左右の端を整えてから、粒の衝突を計算する。
    bounded = apply_outlet(f)
    bounded = apply_inlet(bounded, inlet_velocity)
    post_collision = collide(bounded, tau)

    # 固体のセルでは、衝突前の粒の向きを反転させる。
    solid_mask = np.asarray(mask, dtype=bool)
    reflected = bounce_back(bounded, solid_mask)
    post_collision[solid_mask] = reflected[solid_mask]

    #strem() の目的は、粒を隣のマスへ動かして、流れを前へ進めることです。
    #distributionsをstream()に渡すと、移動したdistributionsを返す。
    return stream(post_collision)





def run(config:SolverConfig) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """目的：計算を進めながら、途中の結果を描画側に少しずつ渡します。"""
    
    #1. 計算に必要なパラメータを設定する。
    tau=relaxation_time(speed=config.speed,diameter=config.diameter,reynolds=config.reynolds)
    
    """"make_cylinder_mask関数を使って、円柱のマスクを作る。
    円柱の中心は、x方向にnx/4、y方向にny/2に設定し、半径はdiameter/2とする。
    make_cylinder_mask関数は、円柱の内部をTrue、外部をFalseとするブール型の配列を返す。"""
    
    cylinder_mask = make_cylinder_mask(ny=config.ny,nx=config.nx,cx=config.nx/4,cy=config.ny/2,r=config.diameter/2)
    #inlet_velocityは、流入境界の速度を設定する。inlet_velocity=[vx,vy]の形である。
    inlet_velocity=[config.speed,0.0]
    f=make_initial(ny=config.ny,nx=config.nx,speed=config.speed)
        
    
    #2. 計算を進める。
    for step_num in range(1, config.steps + 1):
        try:
            f=step(f=f,tau=tau,mask=cylinder_mask,inlet_velocity=inlet_velocity)
            if step_num % config.save_every == 0:
                density, velocity = macroscopic_values(f)

        except ValueError as e:
            raise DivergenceError(f"{step_num}回目で発散しました: {e}") from e
                
        if step_num % config.save_every==0:
            count=step_num
            density, velocity = macroscopic_values(f)
            #fの中には分布関数が入っているので、macroscopic_values関数を使って、(density, velocity)のタプルを返す。
            yield count, density, velocity 

class DivergenceError(Exception):
    """発散エラーを表す例外クラスです。"""
    pass



if __name__ == "__main__":
    config=SolverConfig(reynolds=150)
    if config.reynolds==150:
        print('SolverConfig ok')
    else:
        print('error')
        
    #config save and load test
    save_config(config,'config.json')
    loaded_config=load_config('config.json')
    if config==loaded_config:
        print('save and load ok')
        
    #run test
    config = SolverConfig(nx=100, ny=50, diameter=10, steps=300)
    counts = []
    for count, density, velocity in run(config):
        print(count, density.shape, velocity.shape)
        assert np.isfinite(density).all() and np.isfinite(velocity).all()
        counts.append(count)
    assert counts == [100, 200, 300], counts
    print("run OK")
    
    #divergence test
    bad = SolverConfig(nx=100, ny=50, diameter=10, speed=1.0, reynolds=100000, steps=300)
    try:
        for _ in run(bad):
            pass
    except DivergenceError as exc:
        print("OK:", exc)
    else:
        print("止まりませんでした")