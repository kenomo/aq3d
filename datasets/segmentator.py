import numpy as np
import fire
from loguru import logger
from joblib import Parallel, delayed
import torch
import segmentator as seg

from datasets.base_preprocessing import BasePreprocessing
from datasets.utils import save_data


class Segmentator(BasePreprocessing):
    
    def __init__(
        self,
        raw_dir: str = "./data/scannet/processed",
        processed_dir: str = "./data/scannet/processed",
        modes: tuple = ("train", "val", "test"),
        n_jobs: int = -1,
        max_samples: int = -1,
        kThresh: float = 0.01,
        segMinVerts: int = 20
    ):
        super().__init__(raw_dir, processed_dir, modes, n_jobs, max_samples)

        self.kThresh = kThresh
        self.segMinVerts = segMinVerts
        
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
                database.append(sample)
                
            database_path = self.processed_dir / f"{mode}_database.yaml"
            self._save_yaml(database_path, database)

    def process_scene(self, sample, mode):

        data = torch.tensor(np.load(self.raw_dir / sample["filepath_data"], allow_pickle=True).astype(np.float32))
        faces = torch.tensor(np.load(self.raw_dir / sample["filepath_faces"], allow_pickle=True).astype(np.int64))
        
        # Generate SPPs
        spps = seg.segment_mesh(data[:,:3], faces, kThresh=self.kThresh, segMinVerts=self.segMinVerts)
        
        # Remap spp indices from 0 to N-1
        spps_copy = spps.clone()
        for i, spp in enumerate(torch.unique(spps_copy)):
            spps[spps_copy == spp] = i

        spps = spps.numpy()
        
        # Save data
        processed_filepath = self.processed_dir / mode / sample["name"]
        sample = save_data(processed_filepath, sample, "spps", spps)

        return sample


if __name__ == "__main__":
    fire.Fire(Segmentator)