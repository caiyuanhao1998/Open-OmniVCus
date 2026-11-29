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

<p align="center">
  <img src="../img/demo_1.png" width="45%" alt="1">
  <img src="../img/demo_2.png" width="45%" alt="2">
  <img src="../img/demo_1.gif" width="45%" alt="1">
  <img src="../img/demo_2.gif" width="45%" alt="2">
</p>


&nbsp;

</div>



### Introduction
This part of code implements the training and testing of our method with our constructed data based on the open-source repo `DiffSynth-Studio`, `Wan` series methods, and `VACE`. If you find our repo useful, please give it a star ⭐ and consider citing our paper. Thank you :)

&nbsp;

## 1. Environment Installation

Install from the workspace checkout.

```sh
cd Open-OmniVCus/DiffSynth-Studio
conda create -n wan python=3.11 -y
conda activate wan
pip install -e .
pip install deepspeed lightning
pip install 'imageio[ffmpeg]'
pip install 'diffusers==0.36.0' ftfy 'gradio==6.17.3'
git lfs install
```

Please refer to the folder `Open-OmniVCus/VideoCus-Factory/` for the details of preparing the data

&nbsp;

## 2. Inference
Our open-source implementation is based on `Wan` series methods and `VACE`. Please first download their official models by the auto-downloading of `DiffSynth-Studio` repo when you run our testing code or from their huggingface websites. Then place these models as follow
```sh
|--models
  |--DiffSynth-Studio
    |-- Wan-Series-Converted-Safetensors
  |--PAI
    |-- Wan2.2-VACE-Fun-A14B
  |--Wan-AI
    |-- Wan2.1-T2V-1.3B
    |-- Wan2.1-VACE-1.3B
    |-- Wan2.1-VACE-14B
```
Then download our model from our huggingface website

```sh
git clone https://huggingface.co/CaiYuanhao/OmniVCus
```

Place the models into the folder `models` as

```sh
|--models
  |--OmniVCus
    |-- Wan2.1-OmniVCus-1.3B
    |-- Wan2.1-OmniVCus-Fast-14B
    |-- Wan2.1-OmniVCus-14B
    |-- Wan2.2-OmniVCus-Fast-14B-high
    |-- Wan2.2-OmniVCus-Fast-14B-low
    |-- Wan2.2-OmniVCus-14B-high
    |-- Wan2.2-OmniVCus-14B-low
```

### Gradio demo

Run the local demo from `DiffSynth-Studio` after placing the three Fast
weight directories above. Wan2.2 uses the tokenizer, text encoder, and VAE
from the Wan2.1 Fast bundle.

```sh
python gradio_demo.py
```

Switching models loads the corresponding Depth example and defaults.
Wan2.1 Fast offers Depth 33 and Mask 65, and Wan2.2 Fast offers Depth 11
and Mask 38. Place the test dataset as described below to use the examples.
The right video panel shows generation progress.

You can also try the [online demo on Hugging Face](https://huggingface.co/spaces/CaiYuanhao/OmniVCus).

![OmniVCus online Gradio demo showing Wan2.2 Fast on Depth 11](gif_demo/gradio-demo.png)

We curated a testing dataset with hand written prompts. Please download our testing dataset from the huggingface website as

```sh
git clone https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Test
```

Then place the subfolders into the path `data/examples/omnivcus` as

```sh
|--data
  |--examples
    |--omnivcus
      |-- depth
        |-- single_subject
      |-- mask
        |-- single_subject
```

The commands below run the original OmniVCus and VACE examples. For these 14B scripts,
`--shard_model` loads the BF16 weights into CPU memory and distributes the
model across GPUs in one process. On 24 GiB GPUs, Wan2.1 inference uses five
visible devices. Wan2.2 inference and all three 14B training scripts use
eight. Use `CUDA_VISIBLE_DEVICES` to select cards.

The scripts accept the published `depth/single_subject` and
`mask/single_subject` layout and the flattened layout under `depth` and
`mask`. To check the original 14B installation with a short inference run, append
`--num_frames 5 --num_inference_steps 2`. Inference uses 50 denoising steps
by default for the original models.

### (a) 2.1-1.3B model

```sh
# Our OmniVCus
bash test_2.1_1.3B.sh

# VACE
bash test_2.1_VACE_1.3B.sh
```

Then you will see the following comparison
<p align="center">
<table border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:0;">

  <!-- ===== Row 1 Prompt ===== -->
  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">
      (a1) a woman rolling up a fitted sheet
    </td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/1.3B/26.png" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/1.3B/26_depth.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/1.3B/26.gif" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/1.3B/26_our.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.1-1.3B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.1-1.3B (Ours)</td>
  </tr>


<!-- ===== Row 2 Prompt ===== -->
  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">
      (a2) a church in the winter
    </td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/1.3B/32.png" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/1.3B/32_mask.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/1.3B/32.gif" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/1.3B/32_our.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.1-1.3B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.1-1.3B</td>
  </tr>
</table>
</p>



### (b) 2.1-fast-14B model

```sh
bash test_2.1_fast_14B.sh
```

The examples are saved under `results_video/OmniVCus/14B_2.1_fast`.

Both outputs use the same fused Fast DiT, prompt, reference image, and control video,
with six UniPC steps at 15 fps, 49 frames at 832×480, CFG 1, and seed 0.
The left output uses the official VACE adapter before OmniVCus training.
The right output uses the trained OmniVCus adapter.

<table align="center" border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:0;">

  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">(b1) a man holding a piece of paper in his hands as IMG1</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.1_fast/33.png" width="500" alt="Depth 33 reference image"></td>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.1_fast/33_depth.gif" width="500" alt="Depth 33 control video"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.1_fast/33_vace.gif" width="500" alt="Depth 33 with the official VACE adapter"></td>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.1_fast/33_our.gif" width="500" alt="Depth 33 with the trained OmniVCus adapter"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Official VACE (Before OmniVCus Training)</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Wan2.1-OmniVCus-Fast-14B (Ours)</td>
  </tr>

  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">(b2) a boy as in a medical gown and hairnet in a hospital room</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.1_fast/65.png" width="500" alt="Mask 65 reference image"></td>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.1_fast/65_mask.gif" width="500" alt="Mask 65 control video"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.1_fast/65_vace.gif" width="500" alt="Mask 65 with the official VACE adapter"></td>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.1_fast/65_our.gif" width="500" alt="Mask 65 with the trained OmniVCus adapter"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Official VACE (Before OmniVCus Training)</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Wan2.1-OmniVCus-Fast-14B (Ours)</td>
  </tr>
</table>

### (c) 2.1-14B model



```sh
# Our OmniVCus
bash test_2.1_14B.sh --shard_model

# VACE
bash test_2.1_VACE_14B.sh --shard_model
```

Then you will see the following comparison

<p align="center">
<table border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:0;">

  <!-- ===== Row 1 Prompt ===== -->
  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">
      (c1) a man holding a piece of paper in his hands
    </td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.1/33.png" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.1/33_depth.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.1/33.gif" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.1/33_our.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.1-14B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.1-14B (Ours)</td>
  </tr>


<!-- ===== Row 2 Prompt ===== -->
  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">
      (c2) a boy in a medical gown and hairnet in a hospital room
    </td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.1/65.png" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.1/65_mask.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.1/65.gif" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.1/65_our.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.1-14B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.1-14B (Ours)</td>
  </tr>
</table>
</p>



### (d) 2.2-fast-14B model

```sh
bash test_2.2_fast_14B.sh
```

The examples are saved under `results_video/OmniVCus/14B_2.2_fast`.

Both outputs use the same fused Fast DiT, prompt, reference image, and control video,
with four Euler steps at 16 fps, 49 frames at 832×480, CFG 1, and seed 0.
The left output uses the official VACE adapter before OmniVCus training.
The right output uses the trained OmniVCus adapter.

<table align="center" border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:0;">

  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">(d1) a girl from picking apples from a tree.</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.2_fast/11.png" width="500" alt="Depth 11 reference image"></td>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.2_fast/11_depth.gif" width="500" alt="Depth 11 control video"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.2_fast/11_vace.gif" width="500" alt="Depth 11 with the official VACE adapter"></td>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.2_fast/11_our.gif" width="500" alt="Depth 11 with the trained OmniVCus adapter"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Official VACE (Before OmniVCus Training)</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Wan2.2-OmniVCus-Fast-14B (Ours)</td>
  </tr>

  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">(d2) a man picking up tomatoes as with chopsticks</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.2_fast/38.png" width="500" alt="Mask 38 reference image"></td>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.2_fast/38_mask.gif" width="500" alt="Mask 38 control video"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.2_fast/38_vace.gif" width="500" alt="Mask 38 with the official VACE adapter"></td>
    <td style="border:0;padding:10px;"><img src="gif_demo/14B_2.2_fast/38_our.gif" width="500" alt="Mask 38 with the trained OmniVCus adapter"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Official VACE (Before OmniVCus Training)</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Wan2.2-OmniVCus-Fast-14B (Ours)</td>
  </tr>
</table>

### (e) 2.2-14B model

```sh
# Our OmniVCus
bash test_2.2_14B.sh --shard_model

# VACE
bash test_2.2_VACE_14B.sh --shard_model
```

Then you will see the following comparison

<p align="center">
<table border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:0;">

  <!-- ===== Row 1 Prompt ===== -->
  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">
      (e1) a boy looking into an open refrigerator, with tomatoes and a bottle of water on the floor
    </td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.2/27.png" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.2/27_depth.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.2/27.gif" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.2/27_our.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.2-14B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.2-14B (Ours)</td>
  </tr>


<!-- ===== Row 2 Prompt ===== -->
  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">
      (e2) a woman standing in a room
    </td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.2/54.png" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.2/54_mask.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.2/54.gif" width="500">
    </td>
    <td style="border:0;padding:10px;">
      <img src="gif_demo/14B_2.2/54_our.gif" width="500">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.2-14B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.2-14B (Ours)</td>
  </tr>
</table>
</p>

Run the full Depth and Mask test set with the corresponding script.

```sh
bash test_2.1_1.3B_all.sh
bash test_2.1_fast_14B_all.sh
bash test_2.1_14B_all.sh --shard_model
bash test_2.2_fast_14B_all.sh
bash test_2.2_14B_all.sh --shard_model
```

The Fast scripts use one process with four or eight visible CUDA devices.

&nbsp;

## 3. Training
Before training, please refer to the folder `Open-OmniVCus/VideoCus-Factory` for detailed instruction to prepare the data into the folder `T2V_data` and `T2I_data`

```sh
bash train_2.1_1.3B.sh

bash train_2.1_14B.sh --shard_model

# 2.2_14B model needs two-stage training
bash train_2.2_14B_high.sh --shard_model

bash train_2.2_14B_low.sh --shard_model
```

`Note:` The 2.2-14B version needs to train two models with high and low noise.
The trained Wan2.1-14B and Wan2.2-14B VACE adapters can be used with their
corresponding original and Fast models. Use Diffusers-format adapter weights
with the Fast models. For Wan2.2, load each adapter into its matching expert.

&nbsp;

## 4. Minimal DiT with LE and TAE

[`examples/wanvideo/minimal_dit_le_tae.py`](examples/wanvideo/minimal_dit_le_tae.py)
is a small, self-contained PyTorch implementation of a Diffusion Transformer
with the Lottery Embedding (LE) and Temporally Aligned Embedding (TAE) described
in our paper. It demonstrates both dense mask/depth control and camera-pose
control using pixel-aligned Plucker rays. The example consumes patchified 1-D
tokens and is intended as a readable reference, rather than a replacement for
the full pretrained OmniVCus model.

Run the included tests in the DiffSynth-Studio environment:

```sh
python examples/wanvideo/minimal_dit_le_tae.py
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
