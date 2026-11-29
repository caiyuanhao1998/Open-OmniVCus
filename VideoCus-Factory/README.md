&nbsp;

<div align="center">

<p align="center"> <img src="../img/logo.png" width="250px"> </p>

[![arXiv](https://img.shields.io/badge/arXiv-paper-b31b1b.svg)](https://arxiv.org/abs/2506.23361)&nbsp;
[![project page](https://img.shields.io/badge/project-page-green)](https://caiyuanhao1998.github.io/project/OmniVCus/)&nbsp;
[![知乎 - 解读](../img/zhihu-interpretation.svg)](https://zhuanlan.zhihu.com/p/1988577914237785212)&nbsp;
[![Hugging Face Train Data](https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF&message=Train%20Data&color=yellow)](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Train)&nbsp;
[![Hugging Face Test Data](https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF&message=Test%20Data&color=yellow)](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Test)&nbsp;
[![Hugging Face Model](https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF&message=Model&color=yellow)](https://huggingface.co/CaiYuanhao/OmniVCus)&nbsp;
[![Online Demo](https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Online&message=Demo&color=yellow)](https://huggingface.co/spaces/CaiYuanhao/OmniVCus)&nbsp;

<h4>[NeurIPS 2025] OmniVCus: Feedforward Subject-driven Video Customization with Multimodal Control Conditions</h4> 

<p style="font-size: 20px;">
  Applied in the post-training of
  <img src="https://commons.wikimedia.org/wiki/Special:Redirect/file/Adobe_Corporate_Horizontal_Red_HEX.svg"
      alt="Adobe"
      style="height: 12px !important; width: auto !important; max-width: none !important; display: inline-block !important; vertical-align: middle;">
  <strong>Adobe Firefly Video Foundation Model</strong>
</p>


&nbsp;

</div>



### Introduction
This part of code implements our data construction pipeline, VideoCus-Factory, for multi-modal control subject-driven video customization. If you find our repo useful, please give it a star ⭐ and consider citing our paper. Thank you :)

&nbsp;

<p align="center">
  <img src="../img/data_pipeline.png" alt="pipeline" width="900">
</p>

<p align="center"><strong>Figure 1:</strong> Our Data Construction Pipeline - VideoCus-Factory</p>


&nbsp;

Using our data construction pipeline can generate training data pairs and control conditions from only video data for multi-modal subject-driven video customization. An example is shown as follow.

<p align="center">
<table border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:0;">

  <!-- ===== Row 1 Prompt ===== -->
  <tr>
    <td colspan="3" align="center" style="border:0;padding:6px 10px;font-style:italic;">
      Generated Prompt: a woman and a child playing with a toy train.
    </td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="img/video_data.gif" width="320">
    </td>
    <td style="border:0;padding:10px;">
      <img src="img/entity.png" width="320">
    </td>
    <td style="border:0;padding:10px;">
      <img src="img/aug_entity.png"  width="320">
    </td>
  </tr>

  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Original Video</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Segmented Subject</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Augmented Subject</td>
  </tr>

  <tr>
    <td style="border:0;padding:10px;">
      <img src="img/depth.gif" width="320">
    </td>
    <td style="border:0;padding:10px;">
      <img src="img/mask.gif" width="320">
    </td>
    <td style="border:0;padding:10px;">
      <img src="img/flow.gif" width="320">
    </td>
  </tr>

  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Motion Video</td>
  </tr>

</table>
</p>

&nbsp;

## 1. Environment Installation

```bash
conda create -n videocus_factory python=3.10 -y

conda activate videocus_factory

pip install -e .

pip install transformers==4.47.1

pip install imageio[ffmpeg]

pip install opencv-python

pip install decord
```

&nbsp;

## 2. Data Preparation
For a published OmniVCus split, fetch the original VIDGEN-1M videos
referenced by its pairing CSV. The following example prepares
`part_0_aug.csv` and writes a JSON manifest of the required ZIP entries.

```sh
git lfs install
train_revision=44f70e864617b0209f013bd89b711d30bdf348cb
vidgen_revision=9158f218b6b81694a7809b6ee74e30003d58a70e
mkdir -p T2V_data
huggingface-cli download CaiYuanhao/OmniVCus-Train train_csv/part_0_aug.csv \
  --repo-type dataset --revision "$train_revision" --local-dir T2V_data
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/Fudan-FUXI/VIDGEN-1M T2V_data/VIDGEN-1M
GIT_LFS_SKIP_SMUDGE=1 git -C T2V_data/VIDGEN-1M checkout --detach "$vidgen_revision"
python tools/vidgen_subset.py all \
  --csv T2V_data/train_csv/part_0_aug.csv \
  --pointers T2V_data/VIDGEN-1M \
  --train-revision "$train_revision" --vidgen-revision "$vidgen_revision" \
  --manifest T2V_data/VIDGEN-1M-OmniVCus-required.json \
  --output T2V_data/VIDGEN-1M_unzip \
  --receipt T2V_data/VIDGEN-1M-OmniVCus-download.json
```

Use `part_all_aug.csv` for all published pairs. Repeat the command to
resume and verify existing videos. The clone stores Git LFS pointers and
the tool fetches the required MP4 entries by HTTP range. For data curation
from captions, download `VidGen_1M_video_caption.json` into
`T2V_data/VIDGEN-1M` with the same VIDGEN revision.

```sh
|--T2V_data
  |--VIDGEN-1M
    |-- VidGen_1M_video_caption.json
    |-- VidGen_video_0.zip
    |-- VidGen_video_1.zip
    |-- ...
    |-- VidGen_video_2047.zip
  |--VIDGEN-1M_unzip
    |-- NjDCwU95uGM-Scene-0013.mp4
    |-- eK1N96Zwt-U-Scene-0013.mp4
    |-- x8qD1uU7Hng-Scene-0009.mp4
    |-- y8IQw4dn-JE-Scene-0056.mp4
    |-- zt1GLX-vGl4-Scene-0077.mp4
    |-- ...
```

Download the T2I data as teh random background, place them under the folder `T2I_data`

```sh
mkdir T2I_data
cd T2I_data
huggingface-cli download jackyhate/text-to-image-2M \
    --repo-type dataset \
    --local-dir data_1024_10K \
    --include "data_1024_10K/*"
```

with the following folder structure

```sh
|--T2I_data
  |--data_1024_10K
    |--data_000000
      |--flux_1024_10k_00000000.jpg
      |--flux_1024_10k_00000000.json
      |--flux_1024_10k_00000001.jpg
      |--flux_1024_10k_00000001.json
      |--flux_1024_10k_00000002.jpg
      |--flux_1024_10k_00000002.json
      |--...
```


Download our processed data from the [huggingface website](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Train) as

```sh
git clone https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Train
```

Then place our data into the folder `T2V_data` with the following structure as

```sh
|--T2V_data
  |--json_files
    |--part_0.json
    |--...
    |--part_7.json
  |--label
    |--part_0
    |--...
    |--part_7
  |--train_csv
    |--part_0_aug_depth.csv
    |--part_0_aug_mask.csv
    |--part_0_aug.csv
    |--part_0.csv
    |--...
    |--part_7_aug_depth.csv
    |--part_7_aug_mask.csv
    |--part_7_aug.csv
    |--part_7.csv
    |--part_all_aug_depth.csv
    |--part_all_aug_mask.csv
    |--part_all_aug.csv
    |--part_all.csv
```

`Note:` The folder `json_files` is used for constructing multi-modal control conditions. The folder `label` is our processed data ready to use. 
The folder `train_csv` contains the csv files used to train the T2V models.

&nbsp;

## 3. Download Foundation Model Checkpoints

Our data construction pipeline needs the following foundation models. Please download them and place them into the folder `checkpoints/`

```sh
# sam2_hiera_large
cd checkpoints && \
bash download_ckpts.sh && \
cd ..

# kosmos-2
git clone https://huggingface.co/microsoft/kosmos-2-patch14-224

# if you failed, please try huggingface-cli
huggingface-cli download microsoft/kosmos-2-patch14-224 --local-dir checkpoints/kosmos-2-patch14-224 --local-dir-use-symlinks False
```
`Note:` for other foundation model checkpoints, you can use auto-downloading in our data construction code.


&nbsp;

## 4. Construct Multi-modal Control Conditions
We have provided about 140K processed data in the folder `T2V_data/label`. They are ready to use for training with the csv files in the folder `T2V_data/train_csv`. 
If you want to construct the data your self, please run the following commonds to construct the corresponding control conditions. We develop a data parallel version to speed up the data construction process, please use 8 x 8 GPUs for each condition construction as
```sh
# 1. referece image condition & mask condition
bash process_data_customization.sh --part_id 0
bash process_data_customization.sh --part_id 1
bash process_data_customization.sh --part_id 2
bash process_data_customization.sh --part_id 3
bash process_data_customization.sh --part_id 4
bash process_data_customization.sh --part_id 5
bash process_data_customization.sh --part_id 6
bash process_data_customization.sh --part_id 7

# 2. depth condition
bash process_data_depth.sh --part_id 0
bash process_data_depth.sh --part_id 1
bash process_data_depth.sh --part_id 2
bash process_data_depth.sh --part_id 3
bash process_data_depth.sh --part_id 4
bash process_data_depth.sh --part_id 5
bash process_data_depth.sh --part_id 6
bash process_data_depth.sh --part_id 7

# 3. motion condition
bash process_data_track.sh --part_id 0
bash process_data_track.sh --part_id 1
bash process_data_track.sh --part_id 2
bash process_data_track.sh --part_id 3
bash process_data_track.sh --part_id 4
bash process_data_track.sh --part_id 5
bash process_data_track.sh --part_id 6
bash process_data_track.sh --part_id 7
```

Please note that the depth condition here is predicted from the `Depth-Anything-V2` model. Yet the `Video-Depth-Anything` model is more advanced. Please enter the folder [`Open-OmniVCus/Video-Depth-Anything`](https://github.com/caiyuanhao1998/Open-OmniVCus/tree/master/Video-Depth-Anything) if you want to use the better model.

We also provide the code visualize the track in video, please run

```sh
bash track_vis.sh
```

After constructing the data, you need to generate the csv file for training, run

```sh
python generate_csv_for_all_parts.py
```

After constructing the data, to avoid copy-paste issue in the constructed videos, please run our data augmentation code for the reference image

```sh
bash data_augmentation.sh --part_id 0
bash data_augmentation.sh --part_id 1
bash data_augmentation.sh --part_id 2
bash data_augmentation.sh --part_id 3
bash data_augmentation.sh --part_id 4
bash data_augmentation.sh --part_id 5
bash data_augmentation.sh --part_id 6
bash data_augmentation.sh --part_id 7
```

Then generate the csv training files for the augmented data

```sh
# python convert_csv.py --part_id 0
# ...
# python convert_csv.py --part_id 7
python convert_csv.py --part_id all
```

&nbsp;

## 5. Citation
```sh
@inproceedings{omnivcus,
  title={OmniVCus: Feedforward Subject-driven Video Customization with Multimodal Control Conditions},
  author={Yuanhao Cai and He Zhang and Xi Chen and Jinbo Xing and Kai Zhang and Yiwei Hu and Yuqian Zhou and Zhifei Zhang and Soo Ye Kim and Tianyu Wang and Yulun Zhang and Xiaokang Yang and Zhe Lin and Alan Yuille},
  booktitle={NeurIPS},
  year={2025}
}
```
