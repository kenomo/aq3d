# Adapted from https://github.com/pointcept/pointcept

import numpy as np
import fire
from loguru import logger
from joblib import Parallel, delayed

from datasets.base_preprocessing import BasePreprocessing
from datasets.utils import save_data


class Chunk(BasePreprocessing):
    
    def __init__(
        self,
        raw_dir: str = "./data/scannetpp/processed",
        processed_dir: str = "./data/scannetpp/processed_train_chunked",
        modes: tuple = ("train", "val", "test"),
        copy: tuple = ("val", "test"),
        n_jobs: int = -1,
        chunk_range: tuple = (6, 6),
        chunk_stride: tuple = (3, 3),
        chunk_minimum_size: int = 10000,
        max_samples: int = -1,
    ):
        super().__init__(raw_dir, processed_dir, modes, n_jobs, max_samples)

        self.copy = copy
        self.chunk_range = chunk_range
        self.chunk_stride = chunk_stride
        self.chunk_minimum_size = chunk_minimum_size
        
        for mode in self.modes:
            
            database = self.raw_dir / f"{mode}_database.yaml"
            
            for s in self._load_yaml(database):
                self.files[mode].append(s)
            
            # limit number of samples if max_samples is set
            if self.max_samples > 0:
                self.files[mode] = self.files[mode][:self.max_samples]

    @logger.catch
    def preprocess(self):
        for mode in self.modes:
            database = []
            logger.info(f"Tasks for {mode}: {len(self.files[mode])}.")
            
            parallel_results = Parallel(n_jobs=self.n_jobs, verbose=10)(
                delayed(self.process_scene)(file, mode)
                for file in self.files[mode]
            )
            for sample in parallel_results:
                database.extend(sample)
                
            database_path = self.processed_dir / f"{mode}_database.yaml"
            self._save_yaml(database_path, database)

    def process_scene(self, sample, mode):
        
        if mode in self.copy:
            
            data = np.load(self.raw_dir / sample["filepath_data"], allow_pickle=True)
            spps = np.load(self.raw_dir / sample["filepath_spps"], allow_pickle=True)     
            
            processed_filepath = self.processed_dir / mode / sample["name"]  
            if not processed_filepath.exists():
                processed_filepath.mkdir(parents=True)
                
            sample = save_data(processed_filepath, sample, "data", data)
            sample = save_data(processed_filepath, sample, "spps", spps)
            
            return [sample]
        
        data = np.load(self.raw_dir / sample["filepath_data"], allow_pickle=True)
        spps = np.load(self.raw_dir / sample["filepath_spps"], allow_pickle=True)        
        
        coord = data[:, :3]
        coord = coord - coord.min(axis=0)

        bev_range = coord.max(axis=0)[:2]
        x, y = np.meshgrid(
            np.arange(0, bev_range[0] + self.chunk_stride[0] - self.chunk_range[0], self.chunk_stride[0]),
            np.arange(0, bev_range[1] + self.chunk_stride[1] - self.chunk_range[1], self.chunk_stride[1]),
            indexing="ij",
        )
        chunks = np.concatenate([x.reshape([-1, 1]), y.reshape([-1, 1])], axis=-1)
        
        samples = []
        for idx, chunk in enumerate(chunks):
            mask = (
                (coord[:, 0] >= chunk[0])
                & (coord[:, 0] < chunk[0] + self.chunk_range[0])
                & (coord[:, 1] >= chunk[1])
                & (coord[:, 1] < chunk[1] + self.chunk_range[1])
            )
            if np.sum(mask) < self.chunk_minimum_size:
                continue

            chunk_data = data[mask]
            chunk_spps = spps[mask]
            
            chunk_name = f"{sample['name']}_{idx}"
            
            chunk_sample = {
                "name": chunk_name,
                "original": sample["name"],
                "filepath_data": None,
                "filepath_spps": None,
                "length": len(chunk_data),
            }

            processed_filepath = self.processed_dir / mode / chunk_name
            if not processed_filepath.exists():
                processed_filepath.mkdir(parents=True)
            
            chunk_sample = save_data(processed_filepath, chunk_sample, "data", chunk_data)
            chunk_sample = save_data(processed_filepath, chunk_sample, "spps", chunk_spps)
            samples.append(chunk_sample)
            
        return samples
        
if __name__ == "__main__":
    fire.Fire(Chunk)