"""The stored-picture data every hex-VAE experiment script starts from: spec, train/held-out crops, fixed evaluation crops."""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.library import ImageSet
from research.hex.heximage import HexCrops, HexStore, square_size
from research.hex.pictures import split_held_out
from research.hex.spec import GridSpec

ROWS, COLS = 136, 240
LEVELS = 3


class HexData:
    """One grid's view of the dataset: ``spec`` for the network, ``train`` crops to draw from, fixed ``train_eval`` and ``held_eval`` fields to score on."""

    def __init__(self, grid: str, root: str = "datasets/my_set", folder: str = "d0.866025-b1024-a2-r3-v1", eval_count: int = 8):
        rows = sqlite3.connect(f"{root}/library.sqlite").execute("select id,path,width,height from images").fetchall()
        images = ImageSet(tuple(r[0] for r in rows), {r[0]: r[1] for r in rows}, {r[0]: (r[2], r[3]) for r in rows}, dataset=Path(root).name)
        hexes = HexStore(f"{root}/hex/{folder}").view(images, skip_missing=True)
        train_paths, held_paths = split_held_out([images.paths[i] for i in hexes.ids])
        by_path = {images.paths[i]: i for i in hexes.ids}
        self.train_count, self.held_count = len(train_paths), len(held_paths)
        if grid == "hex":
            self.spec = GridSpec("hex", rows=ROWS, columns=COLS, density=hexes.density, levels=LEVELS, tight=True)
        else:
            width, height = square_size(ROWS, COLS, hexes.density, LEVELS)
            self.spec = GridSpec("square", height=height, width=width, density=hexes.density, levels=LEVELS)

        def crops(paths):
            return HexCrops(hexes, columns=COLS, rows=ROWS, seed=0, ids=[by_path[p] for p in paths], mode=grid, levels=LEVELS)

        self.train = crops(train_paths)
        self.train_eval = self.train.fixed(eval_count)
        self.held_eval = crops(held_paths).fixed(eval_count)
