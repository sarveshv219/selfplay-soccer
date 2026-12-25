"""Training terrain shared by every Joga skill (Table III: 50% flat, 50%
height noise in [0, 1] cm).

Two 60 x 60 m tiles from mjlab's terrain generator in curriculum layout, which
gives each sub-terrain exactly one column, so there is exactly one flat tile
and one noise tile; ``proportion`` spawns half the envs on each. Envs are
separate worlds, so all share the tiles without interacting. An episode covers
up to ~40 m in 20 s; a robot leaving the terrain ends its episode as a
time-out (mjlab ``out_of_terrain_bounds``), not a failure. ASSUMPTIONS.md.
"""

from __future__ import annotations

from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.heightfield_terrains import HfRandomUniformTerrainCfg
from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

__all__ = ["TILE_SIZE", "NOISE_RANGE", "joga_terrain_cfg"]

TILE_SIZE = (60.0, 60.0)
NOISE_RANGE = (0.0, 0.01)
NOISE_STEP = 0.001
"""mjlab's default 5 mm step would quantize [0, 1] cm to three levels."""


def joga_terrain_cfg() -> TerrainEntityCfg:
    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=TILE_SIZE,
            num_rows=1,
            num_cols=2,
            curriculum=True,
            sub_terrains={
                "flat": BoxFlatTerrainCfg(proportion=0.5, size=TILE_SIZE),
                "noise": HfRandomUniformTerrainCfg(
                    proportion=0.5, size=TILE_SIZE, noise_range=NOISE_RANGE,
                    noise_step=NOISE_STEP, vertical_scale=NOISE_STEP),
            },
        ),
    )
