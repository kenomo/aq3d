<div align="center">
  <h1 align="center">AQ3D: Adaptive Query Transformer for 3D Instance Segmentation</h1>

  <div align="center">
    <a href="https://scholar.google.com/citations?user=lmAGA1oAAAAJ&hl=en&oi=ao"><strong>Keno Moenck</strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=P9hHv2AAAAAJ&hl=en"><strong>Thorsten Schüppstuhl</strong></a>
    <br />
    Hamburg University of Technology (TUHH)
  </div>

  <h3 align="center">🧾 <a href="https://doi.org/10.48550/arXiv.2608.30618">10.48550/arXiv.2608.30618</a></h3>

  <div align="center">

  [![arXiv](https://img.shields.io/badge/arXiv-red?logo=arxiv)](https://arxiv.org/abs/2608.30618)
  [![HuggingFace](https://img.shields.io/badge/HuggingFace-weights-yellow)](https://huggingface.co/kenomo/aq3d)
  [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/kenomo/aq3d/pulls)
  <br />
  [![pytorch](https://img.shields.io/badge/PyTorch-2.7.1%2B-red)](https://pytorch.org/get-started/locally/)
  [![lightning](https://img.shields.io/badge/PyTorch--Lightning-792EE5?style=flat&logo=lightning&logoColor=white)](https://lightning.ai/)
  [![hydra](https://img.shields.io/badge/Config-Hydra_1.3-89b8cd)](https://hydra.cc/)
  <br />
  [![Demo](https://img.shields.io/badge/HuggingFace-Demo-yellow)](https://huggingface.co/spaces/kenomo/aq3d-instance-segmentation)
  
  </div>

</div>

<br />


# 📢 News

<details>
<summary>Demo: try AQ3D in your browser on Hugging Face Spaces</summary>
<p align="left">
  <a href="https://huggingface.co/spaces/hugging-apps/aq3d-instance-segmentation">
    <img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md.svg" alt="Open in Hugging Face Spaces">
  </a>
</p>
</details>
<details>
<summary>ScanNetV2 Benchmark: AQ3D achieves mAP: 65.6 and AP@50: 83.4 (screenshots from August 26, 2026)</summary>
<p align="center">
  <img src="doc/great_success_scannet_map.png" width="600">
</p>
<p align="center">
  <img src="doc/great_success_scannet_ap50.png" width="600">
</p>
</details>
<details>
<summary>ScanNet200 Benchmark: AQ3D achieves mAP: 38.5 and AP@50: 49.1 (screenshots from August 26, 2026)</summary>
<p align="center">
  <img src="doc/great_success_scannet200_map.png" width="600">
</p>
<p align="center">
  <img src="doc/great_success_scannet200_ap50.png" width="600">
</p>
</details>
<details>
<summary>ScanNet++V2 Benchmark: AQ3D achieves mAP: 38.0 and AP@50: 55.7 (screenshots from August 26, 2026)</summary>
<p align="center">
  <img src="doc/great_success_scannetpp_map.png" width="600">
</p>
<p align="center">
  <img src="doc/great_success_scannetpp_ap50.png" width="600">
</p>
</details>

<br />


# 💾 AQ3D Results

<table><thead>
  <tr>
    <th></th>
    <th></th>
    <th colspan="2" style="text-align: center;">Validation</th>
    <th colspan="2" style="text-align: center;">Test</th>
    <th style="text-align: left;">Weights</th>
  </tr>
  <tr>
    <th>Dataset</th>
    <th>Backbone</th>
    <th style="text-align: center;">mAP</th>
    <th style="text-align: center;">AP@50</th>
    <th style="text-align: center;">mAP</th>
    <th style="text-align: center;">AP@50</th>
    <th style="text-align: center;"></th>
  </tr></thead>
<tbody>
  <tr>
    <td>ScanNetV2</td>
    <td>Sparse UNet (44M)</td>
    <td style="text-align: center;">65.6</td>
    <td style="text-align: center;">82.1</td>
    <td style="text-align: center;">65.6</td>
    <td style="text-align: center;">83.4</td>
    <td style="text-align: left;"><a href="https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannet_spunet.pth">aq3d_scannet_spunet.pth</a></td>
  </tr>
  <tr>
    <td rowspan="2">ScanNet200</td>
    <td>Sparse UNet (44M)</td>
    <td style="text-align: center;">39.6</td>
    <td style="text-align: center;">49.7</td>
    <td style="text-align: center;">-</td>
    <td style="text-align: center;">-</td>
    <td style="text-align: left;"><a href="https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannet200_spunet.pth">aq3d_scannet200_spunet.pth</a></td>
  </tr>
  <tr>
    <td>Volt-B (88M)</td>
    <td style="text-align: center;">44.1</td>
    <td style="text-align: center;">55.1</td>
    <td style="text-align: center;">38.5</td>
    <td style="text-align: center;">49.1</td>
    <td style="text-align: left;"><a href="https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannet200_volt.pth">aq3d_scannet200_volt.pth</a></td>
  </tr>
  <tr>
    <td rowspan="2">ScanNet++V2</td>
    <td>Sparse UNet (44M)</td>
    <td style="text-align: center;">36.9</td>
    <td style="text-align: center;">53.2</td>
    <td style="text-align: center;">-</td>
    <td style="text-align: center;">-</td>
    <td style="text-align: left;"><a href="https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannetpp_spunet.pth">aq3d_scannetpp_spunet.pth</a></td>
  </tr>
  <tr>
    <td>Volt-B (88M)</td>
    <td style="text-align: center;">38.3</td>
    <td style="text-align: center;">57.1</td>
    <td style="text-align: center;">38.0</td>
    <td style="text-align: center;">55.7</td>
    <td style="text-align: left;"><a href="https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannetpp_volt.pth">aq3d_scannetpp_volt.pth</a></td>
  </tr>
</tbody>
</table>

<table><thead>
  <tr>
    <th></th>
    <th></th>
    <th colspan="2" style="text-align: center;">Area 5</th>
    <th colspan="2" style="text-align: center;">6-fold</th>
    <th style="text-align: left;">Weights</th>
  </tr>
  <tr>
    <th>Dataset</th>
    <th>Backbone</th>
    <th style="text-align: center;">AP@50</th>
    <th style="text-align: center;">AP@25</th>
    <th style="text-align: center;">AP@50</th>
    <th style="text-align: center;">AP@25</th>
    <th></th>
  </tr></thead>
<tbody>
  <tr>
    <td>S3DIS</td>
    <td>Sparse UNet (44M)</td>
    <td style="text-align: center;">71.5</td>
    <td style="text-align: center;">77.4</td>
    <td style="text-align: center;">77.4</td>
    <td style="text-align: center;">83.8</td>
    <td style="text-align: left;"><a href="https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_s3dis_spunet.pth">aq3d_s3dis_spunet_val_area_5.pth</a></td>
  </tr>
</tbody>
</table>


# 🛠️ Installation
We provide a ready-to-use [Dockerfile](docker/Dockerfile) with all required dependencies (CUDA 12.8, PyTorch 2.7.1, spconv, FlashAttention, Pointcept, segmentator, etc.) together with a matching [devcontainer configuration](.devcontainer/devcontainer.json) for VS Code. If you have the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) and the NVIDIA Container Toolkit installed, simply open the repository in VS Code and select **"Reopen in Container"** — this builds the image and drops you into a fully configured, GPU-enabled environment. Alternatively, build and run the image manually:
```bash
docker build -t aq3d -f docker/Dockerfile .
docker run --gpus all --ipc=host -v "$(pwd)":/workspace -w /workspace -it aq3d bash
```
If you prefer a native (non-Docker) setup, install the Python dependencies listed in `requirements.txt` (or `requirements_frozen.txt` for the exact, pinned versions we used) yourself, alongside the system/CUDA libraries listed in the Dockerfile.

This repository depends on the [ScanNet](https://github.com/ScanNet/ScanNet) toolkit and [Pointcept](https://github.com/Pointcept/Pointcept), which are included as git submodules. After cloning the repository, fetch them with:
```bash
git submodule update --init
```


# 🗄️ Data
AQ3D is trained and evaluated on [ScanNetV2/ScanNet200](http://www.scan-net.org/), [ScanNet++V2](https://kaldir.vc.in.tum.de/scannetpp/) and [S3DIS](https://docs.google.com/forms/d/e/1FAIpQLScDimvNMCGhy_rmBA2gHfDu3naktRm6A8BPwAWWDv-Uhm6Shw/viewform?c=0&w=1). All datasets require registering with the respective dataset authors to obtain download access, after which the preprocessing scripts below convert the raw scans into the point cloud format (coordinates, colors, normals, semantic/instance labels) expected by the dataloaders. For ScanNetV2/ScanNet200 and ScanNet++, an over-segmentation is additionally computed with [Segmentator](https://github.com/ScanNet/ScanNet/tree/master/Segmentator) and used for superpoint pooling/grouping; for S3DIS, superpoints are generated on the fly instead (see [S3DIS](#s3dis)).

## ScanNetV2 and ScanNet200
Copy the raw dataset into `data/scannet/raw` and run the commands below. The first pair of commands preprocesses the standard 20-class ScanNetV2 benchmark into `data/scannet/processed`; the second pair preprocesses the same scans with the 200-class ScanNet200 label set into `data/scannet/processed200`. In both cases, `segmentator` is run afterwards on the preprocessed data to compute the superpoints:
```bash
python -m datasets.scannet.scannet_3d_preprocessing preprocess \
    --raw_dir="./data/scannet/raw" --processed_dir="./data/scannet/processed"
python -m datasets.segmentator preprocess \
    --raw_dir="./data/scannet/processed" --processed_dir="./data/scannet/processed"
```
```bash
python -m datasets.scannet.scannet_3d_preprocessing preprocess --scannet200=True \
    --raw_dir="./data/scannet/raw" --processed_dir="./data/scannet/processed200"
python -m datasets.segmentator preprocess \
    --raw_dir="./data/scannet/processed200" --processed_dir="./data/scannet/processed200"
```

## ScanNet++V2
Copy the raw dataset into `data/scannetpp/raw` and run the commands below. As with ScanNet, scans are first preprocessed into `data/scannetpp/processed` and `segmentator` is run on them to compute superpoints. Since ScanNet++ scenes are considerably larger than ScanNet scenes, they are additionally split into overlapping spatial chunks with `datasets.chunk`, written to `data/scannetpp/processed_train_chunked`, which is the data split actually used for training:
```bash
python -m datasets.scannetpp.scannetpp_3d_preprocessing preprocess \
    --raw_dir="./data/scannetpp/raw" --processed_dir="./data/scannetpp/processed"
python -m datasets.segmentator preprocess \
    --raw_dir="./data/scannetpp/processed" --processed_dir="./data/scannetpp/processed" \
    --kThresh=0.2 --segMinVerts=100
python -m datasets.chunk preprocess \
    --raw_dir="./data/scannetpp/processed" --processed_dir="./data/scannetpp/processed_train_chunked" \
    --chunk_range="(6, 6)" --chunk_stride="(3, 3)" --chunk_minimum_size=10000
cp ./data/scannetpp/processed/label_database.yaml ./data/scannetpp/processed_train_chunked/label_database.yaml
```
Within this work, by default only the training split is chunked, while the validation/test splits are copied as-is so that evaluation is still performed on full, unchunked scenes. When you also want to chunk the validation split (set `--modes` and `--copy` accordingly):
```bash
python -m datasets.chunk preprocess \
    --raw_dir="./data/scannetpp/processed" --processed_dir="./data/scannetpp/processed_train_val_chunked" \
    --chunk_range="(6, 6)" --chunk_stride="(3, 3)" --chunk_minimum_size=10000 \
    --modes="('train', 'val', 'test')" --copy="('test')"
cp ./data/scannetpp/processed/label_database.yaml ./data/scannetpp/processed_train_val_chunked/label_database.yaml
```

## S3DIS
Download `Stanford3dDataset_v1.2.zip` and extract it into `data/s3dis/raw`, so that the six areas are located at `data/s3dis/raw/Stanford3dDataset_v1.2/Area_<1-6>`. The raw data needs two fixes before preprocessing: one annotation file contains a stray control character that breaks parsing, and one annotation file is duplicated, which would otherwise be read as an additional wall instance:
```bash
sed -i '323474s/\x10//' "./data/s3dis/raw/Stanford3dDataset_v1.2/Area_5/office_19/Annotations/ceiling_1.txt"
rm "./data/s3dis/raw/Stanford3dDataset_v1.2/Area_5/office_36/Annotations/wall_3 (1).txt"
```
Then run the preprocessing, which merges the per-instance annotation files of each room into one point cloud with the 13 S3DIS classes and writes one folder and one database file (`Area_<1-6>_database.yaml`) per area into `data/s3dis/processed`:
```bash
python -m datasets.s3dis.s3dis_3d_preprocessing preprocess \
    --raw_dir="./data/s3dis/raw/Stanford3dDataset_v1.2" --processed_dir="./data/s3dis/processed"
```
S3DIS differs from the ScanNet datasets:
- **Normals** are estimated from the points during preprocessing (Open3D, 30 nearest neighbors).
- **Superpoints:** The `s3dis` transforms build the superpoints on the fly as grid patches with an edge length of 15 cm (`data.transforms.patch_size`).
- **Splits:** No train/val split is written during preprocessing. The area held out for validation is selected at training/evaluation time via `data.val_area` (see [AQ3D](#aq3d)).


# 🏋️‍♂️ Training
Training is driven by [Hydra](https://hydra.cc/) configs under [configs](configs) and launched via `src/train.py`. Below we describe how to obtain pretrained backbone weights, the available AQ3D model/data/transform combinations, and how to train the other models ([SPFormer](https://github.com/sunjiahao1999/SPFormer), [MAFT](https://github.com/JIA-Lab-research/Mask-Attention-Free-Transformer), [Relation3D](https://github.com/Howard-coder191/Relation3D)), and the sparse UNet backbone for semantic segmentation, which we ship with this codebase.

## Backbones
AQ3D uses either a sparse UNet or [Volt](https://github.com/YilmazKadir/Volt) as its point cloud backbone. Both are initialized from pretrained weights before AQ3D training rather than trained from scratch; download the weights relevant to the backbone/dataset combination you want to train, as described below.

### Volt
Official Volt backbone weights, released by the Volt authors:
```bash
mkdir -p weights/volt
curl -L -o weights/volt/volt-base-scannet200.pth https://huggingface.co/KadirYilmaz/Volt/resolve/main/Volt_experiments/joint_training_base/scannet200/model/model_last.pth
curl -L -o weights/volt/volt-base-scannetpp.pth https://huggingface.co/KadirYilmaz/Volt/resolve/main/Volt_experiments/joint_training_base/scannetpp/model/model_last.pth
```
### Sparse UNet from SSTNet (SPFormer, MAFT, Relation3D)
The sparse UNet checkpoint pretrained by [SSTNet](https://github.com/Gorilla-Lab-SCUT/SSTNet), used to initialize the sparse UNet backbone when training SPFormer, MAFT, and Relation3D, following those methods' official setup:
```bash
curl -L -o weights/sstnet_pretrain.pth "https://drive.usercontent.google.com/download?id=1vucwdbm6pHRGlUZAYFdK9JmnPVerjNuD&export=download&confirm=t"
```
### Sparse UNet for AQ3D
The sparse UNet backbone, pretrained via semantic segmentation on ScanNet, used to initialize the sparse UNet backbone for AQ3D training:
```bash
curl -L -o weights/sparse_unet.pth https://huggingface.co/kenomo/aq3d/resolve/main/weights/sparse_unet.pth
```


## Models

### AQ3D
The table below lists all AQ3D dataset/backbone combinations we support, along with the corresponding Hydra `model`, `data/datasets`, and `data/transforms` config names to substitute into the training command:

| Dataset | Backbone | Batch size | Epochs | Model | Data | Transforms |
| --- | --- | --- | --- | --- | --- | --- |
| ScanNetV2 | Sparse UNet | 4 | 512 | `aqtd_scannet` | `scannet_instance_coord_color_normal` | `scannet_spformer_like` |
| ScanNet200 | Sparse UNet | 4 | 512 | `aqtd_scannet200` | `scannet200_instance_coord_color_normal` | `scannet_spformer_like` |
| ScanNet200 | Volt | 4 | 384 | `aqtd_volt_scannet200` | `scannet200_instance_color_normal` | `scannet_spformer_like` |
| ScanNet++V2 | Sparse UNet | 4 | 512 |  `aqtd_scannetpp` | `scannetpp_instance_coord_color_normal` | `scannetpp_spformer_like` |
| ScanNet++V2 | Volt | 8 | 384 | `aqtd_volt_scannetpp` | `scannetpp_instance_color_normal` | `scannetpp_volt` |
| S3DIS | Sparse UNet | 4 | 256 | `aqtd_s3dis` | `s3dis_instance_coord_color_normal` | `s3dis` |

Replace `<model>`, `<data>`, `<transforms>`, `<batch_size>` and `<epochs>` with the values from the table above, and `<PROJECT-XY>`/`<RUN-NAME>` with your [Weights & Biases](https://wandb.ai/) project and run name to launch training:
```bash
python src/train.py model=<model> trainer.max_epochs=<epochs> data.batch_size=<batch_size> \
  data/datasets=<data> data/transforms=<transforms> \
  logger=wandb logger.wandb.project=<PROJECT-XY> +logger.wandb.name=<RUN-NAME>
```

If your GPU cannot fit the batch size above, use gradient accumulation to reach the same effective batch size at lower memory cost (here, an accumulation of 2 steps at batch size 4 reproduces an effective batch size of 8, e.g. for `aqtd_volt_scannetpp`):
```bash
python src/train.py model=<model> trainer.max_epochs=<epochs> \
  data.batch_size=4 +trainer.accumulate_grad_batches=2 \
  data/datasets=<data> data/transforms=<transforms> \
  logger=wandb logger.wandb.project=<PROJECT-XY> +logger.wandb.name=<RUN-NAME>
```

For larger scenes/batch sizes (e.g. ScanNet++V2), CUDA memory fragmentation can trigger out-of-memory errors despite enough total memory being free. Setting the following environment variable before launching training mitigates this:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

To evaluate on the chunked validation split of ScanNet++ during training, point the dataloaders at `processed_train_val_chunked` instead of the default `processed_train_chunked` directory:
```bash
data.train_dataset.data_dir="data/scannetpp/processed_train_val_chunked"
data.val_dataset.data_dir="data/scannetpp/processed_train_val_chunked"
```

When using [Volt](https://github.com/YilmazKadir/Volt) as a backbone, add gradient clipping:
```bash
+trainer.gradient_clip_val=10.0
+trainer.gradient_clip_algorithm="norm"
```

On S3DIS, one area is held out for validation and the remaining five areas are used for training. The held-out area defaults to Area 5 and is changed with the flag below; for 6-fold cross-validation, train one model per area:
```bash
data.val_area=<1-6>
```
To evaluate a trained S3DIS checkpoint on its held-out area, pass the same `data.val_area` to `src/eval.py`:
```bash
python src/eval.py model=aqtd_s3dis ckpt_path=<CKPT-PATH> data.val_area=5 \
  data/datasets=s3dis_instance_coord_color_normal data/transforms=s3dis
```
For training S3DIS, we initialized AQ3D from the ScanNetV2 AQ3D checkpoint (`aq3d_scannet_spunet.pth`, see [AQ3D ScanNetV2](#aq3d-scannetv2) for the download).

### Sparse UNet (semantic segmentation as pre-training)
To obtain the "Sparse UNet for AQ3D" backbone weights referenced above, the sparse UNet is first pretrained on *semantic segmentation of superpoints* (second following command) on ScanNet. The task includes the superpoint pooling mechanism as used in AQ3D.
```bash
python src/train.py model=spunet trainer.max_epochs=256 data.batch_size=8 \
  data/datasets=scannet_semantic_coord_color_normal data/transforms=scannet_spformer_like \
  logger=csv
python src/train.py model=spunet_superpoint trainer.max_epochs=256 data.batch_size=8 \
  data/datasets=scannet_semantic_superpoint_coord_color_normal data/transforms=scannet_spformer_like \
  logger=csv
```

### SPFormer
Reference reimplementation of [SPFormer](https://github.com/sunjiahao1999/SPFormer), shipped within this codebase:
```bash
python src/train.py model=spformer_like trainer.max_epochs=512 data.batch_size=4 \
  data/datasets=scannet_instance_coord_color_normal data/transforms=scannet_spformer_like \
  logger=wandb logger.wandb.project=<PROJECT-XY> +logger.wandb.name=<RUN-NAME>
```

### MAFT
Reference reimplementation of [MAFT](https://github.com/JIA-Lab-research/Mask-Attention-Free-Transformer), shipped within this codebase (without **attention_rpe_ops** overhead):
```bash
python src/train.py model=maft_like trainer.max_epochs=512 data.batch_size=4 \
  data/datasets=scannet_instance_coord_color_normal data/transforms=scannet_spformer_like \
  logger=wandb logger.wandb.project=<PROJECT-XY> +logger.wandb.name=<RUN-NAME>
```

### Relation3D
Reference reimplementation of [Relation3D](https://github.com/Howard-coder191/Relation3D), shipped within this codebase (without **attention_rpe_ops** overhead). This model additionally requires the `spatials` and `spgtindices` instance keys to be produced by the dataloader, which is enabled via the flags below:
```bash
python src/train.py model=relation3d_like trainer.max_epochs=512 data.batch_size=4 \
  data/datasets=scannet_instance_coord_color_normal data/transforms=scannet_spformer_like \
  data.train_dataset.instance_keys=['spatials','spgtindices'] \
  data.val_dataset.instance_keys=['spatials','spgtindices'] \
  logger=wandb logger.wandb.project=<PROJECT-XY> +logger.wandb.name=<RUN-NAME>
```


# 💾 Checkpoints
We release the pretrained AQ3D checkpoints corresponding to the results reported in the [AQ3D Results](#-aq3d-results) table above, one per dataset/backbone combination. Download the weight file into `weights/` (matching the `ckpt_path` used below), then run the corresponding `src/eval.py` command to reproduce our reported numbers. `data/datasets`/`data/transforms` must match the ones the checkpoint was trained with.

## AQ3D ScanNetV2
**Sparse UNet as backbone:**
```bash
curl -L -o weights/aq3d_scannet_spunet.pth https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannet_spunet.pth
python src/eval.py model=aqtd_scannet +weights_only=True ckpt_path='weights/aq3d_scannet_spunet.pth' data/datasets=scannet_instance_coord_color_normal data/transforms=scannet_spformer_like
```

## AQ3D ScanNet200
**Sparse UNet as backbone:**
```bash
curl -L -o weights/aq3d_scannet200_spunet.pth https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannet200_spunet.pth
python src/eval.py model=aqtd_scannet200 +weights_only=True ckpt_path='weights/aq3d_scannet200_spunet.pth' data/datasets=scannet200_instance_coord_color_normal data/transforms=scannet_spformer_like
```
**Volt as backbone:**
```bash
curl -L -o weights/aq3d_scannet200_volt.pth https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannet200_volt.pth
python src/eval.py model=aqtd_volt_scannet200 +weights_only=True ckpt_path='weights/aq3d_scannet200_volt.pth' data/datasets=scannet200_instance_color_normal data/transforms=scannet_spformer_like
```

## AQ3D ScanNet++V2
**Sparse UNet as backbone:**
```bash
curl -L -o weights/aq3d_scannetpp_spunet.pth https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannetpp_spunet.pth
python src/eval.py model=aqtd_scannetpp +weights_only=True ckpt_path='weights/aq3d_scannetpp_spunet.pth' data/datasets=scannetpp_instance_coord_color_normal data/transforms=scannetpp_spformer_like data.val_dataset.data_dir="data/scannetpp/processed_train_val_chunked"
```
**Volt as backbone:**
```bash
curl -L -o weights/aq3d_scannetpp_volt.pth https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_scannetpp_volt.pth
python src/eval.py model=aqtd_volt_scannetpp +weights_only=True ckpt_path='weights/aq3d_scannetpp_volt.pth' data/datasets=scannetpp_instance_color_normal data/transforms=scannetpp_volt data.val_dataset.data_dir="data/scannetpp/processed_train_val_chunked"
```

## AQ3D S3DIS
```bash
curl -L -o weights/aq3d_s3dis_spunet_val_area_5.pth https://huggingface.co/kenomo/aq3d/resolve/main/weights/aq3d_s3dis_spunet.pth
python src/eval.py model=aqtd_s3dis +weights_only=True ckpt_path='weights/aq3d_s3dis_spunet_val_area_5.pth' data/datasets=s3dis_instance_coord_color_normal data/transforms=s3dis data.val_area=5
```


# ✍ Citation
If you find __AQ3D__ useful to your work/research, please cite:
```bibtex
@misc{Moenck.2026,
	title = {AQ3D: Adaptive Query Transformer for 3D Instance Segmentation}, 
	author = {Moenck, Keno and Schüppstuhl, Thorsten},
	year = {2026},
	url = {https://arxiv.org/abs/2608.30618},
	doi = {https://doi.org/10.48550/arXiv.2608.30618}
}
```


# 🙏 Acknowledgment
This codebase builds on and reuses components from several excellent open-source projects — in particular the data processing and backbone infrastructure of [Pointcept](https://github.com/pointcept/pointcept), data preprocessing pipelines of [Mask3D](https://github.com/jonasschult/mask3d), the sparse UNet implementation of [gorilla3d](https://github.com/Gorilla-Lab-SCUT/gorilla-3d), the [Volt](https://github.com/YilmazKadir/Volt) point cloud backbone, and the [SPFormer](https://github.com/sunjiahao1999/SPFormer), [MAFT](https://github.com/JIA-Lab-research/Mask-Attention-Free-Transformer), [Relation3D](https://github.com/Howard-coder191/Relation3D), and [OneFormer3D](https://github.com/filaPro/oneformer3d) baselines. We thank the respective authors for open-sourcing their work.
