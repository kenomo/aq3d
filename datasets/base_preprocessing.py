# Adapted from https://github.com/jonasschult/mask3d

import yaml
import json
from pathlib import Path

import numpy as np
from fire import Fire
from loguru import logger


class BasePreprocessing:
    def __init__(
        self,
        raw_dir: str = "./data/dataset/raw/",
        processed_dir: str = "./data/dataset/processed/",
        modes: tuple = ("train", "val", "test"),
        n_jobs: int = -1,
        max_samples: int = -1,
    ):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.n_jobs = n_jobs
        self.max_samples = max_samples

        if not isinstance(modes, (list, tuple)):
            modes = [modes]
        for mode in modes:
            if mode not in ["train", "val", "test"]:
                logger.error("Modes must be a list of train, val, test.")
                raise ValueError
        self.modes = modes

        if not self.raw_dir.exists():
            logger.error("Raw data folder doesn't exist")
            raise FileNotFoundError
        if self.processed_dir.exists() is False:
            self.processed_dir.mkdir(parents=True)

        self.files = {}
        for mode in self.modes:
            self.files.update({mode: []})

    def preprocess(self):
        raise NotImplementedError

    @classmethod
    def _read_json(cls, path):
        with open(path) as f:
            file = json.load(f)
        return file

    @classmethod
    def _save_yaml(cls, path, file):
        with open(path, "w") as f:
            yaml.safe_dump(
                file, f, default_style=None, default_flow_style=False
            )

    @classmethod
    def _dict_to_yaml(cls, dictionary):
        if not isinstance(dictionary, dict):
            return
        for k, v in dictionary.items():
            if isinstance(v, dict):
                cls._dict_to_yaml(v)
            if isinstance(v, np.ndarray):
                dictionary[k] = v.tolist()
            if isinstance(v, Path):
                dictionary[k] = str(v)

    @classmethod
    def _load_yaml(cls, filepath):
        with open(filepath) as f:
            file = yaml.safe_load(f)
        return file
    

if __name__ == "__main__":
    Fire(BasePreprocessing)