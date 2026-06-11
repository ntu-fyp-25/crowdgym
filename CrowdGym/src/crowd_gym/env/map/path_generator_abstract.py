from abc import ABC, abstractmethod
from pathlib import Path
import random

import numpy as np


class PathGeneratorAbstract(ABC):
    '''
    An Abstract function for path generation.
    '''
    def __init__(self, folder: Path | str | None = None):
        super().__init__()

        if folder is None:
            self.set_folder("_precomputed_navigations")
        else:
            self.set_folder(folder)

    def set_folder(self, folder: Path | str):
        '''Helper function to set the folder path the generated mesh is cached to.'''
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        return self

    @abstractmethod
    def generate_map(self, save_map: bool):
        pass

    @abstractmethod
    def generate_path(self, startx: float, starty: float, endx: float, endy: float, rng: random.Random) -> np.ndarray:
        pass
