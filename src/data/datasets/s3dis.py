from typing import Any, Optional, Sequence
import logging

from .point_dataset import PointDataset


class S3DIS(PointDataset):
    """S3DIS with a selectable validation area.

    The scenes are read from the per-area databases Area_<i>_database.yaml written by
    datasets/s3dis/s3dis_3d_preprocessing.py, so no train/val databases are needed.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        task: str = "semantic_segmentation",
        val_area: int = 5,
        train_areas: Optional[Sequence[int]] = None,
        areas: Sequence[int] = (1, 2, 3, 4, 5, 6),
        **kwargs: Any,
    ) -> None:
        # set before super().__init__, which loads the split database
        self.val_area = int(val_area)
        self.train_areas = [int(a) for a in train_areas] if train_areas is not None else [int(a) for a in areas if int(a) != self.val_area]
        assert self.val_area not in self.train_areas, f"Area {self.val_area} is used for training and validation."

        super().__init__(
            data_dir=data_dir,
            split=split,
            task=task,
            **kwargs
        )
        logging.info(f"S3DIS {self.split}: areas {self.split_areas}, {len(self.data)} scenes")

    @property
    def split_areas(self):
        if self.split == "train":
            return self.train_areas
        if self.split in ["val", "test"]:
            return [self.val_area]
        return sorted(self.train_areas + [self.val_area])  # train_val

    def _load_split_database(self):
        data = []
        for area in self.split_areas:
            path = self.data_dir / f"Area_{area}_database.yaml"
            if not path.exists():
                raise RuntimeError(f"Generate {path} first (datasets/s3dis/s3dis_3d_preprocessing.py)")
            data.extend(self._load_yaml(path))
        return data
