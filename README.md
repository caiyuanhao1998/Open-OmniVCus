&nbsp;

<div align="center">

<p align="center"> <img src="img/logo.png" width="250px"> </p>

[![arXiv](https://img.shields.io/badge/arXiv-paper-b31b1b.svg)](https://arxiv.org/abs/2506.23361)&nbsp;
[![project page](https://img.shields.io/badge/project-page-green)](https://caiyuanhao1998.github.io/project/OmniVCus/)&nbsp;
[![知乎 - 解读](img/zhihu-interpretation.svg)](https://zhuanlan.zhihu.com/p/1988577914237785212)&nbsp;
[![Hugging Face Train Data](https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF&message=Train%20Data&color=yellow)](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Train)&nbsp;
[![Hugging Face Test Data](https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF&message=Test%20Data&color=yellow)](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Test)&nbsp;
[![Hugging Face Model](https://img.shields.io/static/v1?label=%F0%9F%A4%97%20HF&message=Model&color=yellow)](https://huggingface.co/CaiYuanhao/OmniVCus)&nbsp;
[![Online Demo](https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Online&message=Demo&color=yellow)](https://huggingface.co/spaces/CaiYuanhao/OmniVCus)&nbsp;

<h4><img src="img/readme-title.svg" alt="[NeurIPS 2025] OmniVCus: Feedforward Subject-driven Video Customization with Multimodal Control Conditions"></h4>

<p style="font-size: 20px;">
  Applied in the post-training of
  <img src="https://commons.wikimedia.org/wiki/Special:Redirect/file/Adobe_Corporate_Horizontal_Red_HEX.svg"
      alt="Adobe"
      style="height: 12px !important; width: auto !important; max-width: none !important; display: inline-block !important; vertical-align: middle;">
  <strong>Adobe Firefly Video Foundation Model</strong>
</p>

<p align="center">
  <img src="img/demo_1.png" width="48%" alt="abo">
  <img src="img/demo_2.png" width="48%" alt="gso">
  <img src="img/demo_1.gif" width="48%" alt="flux_1">
  <img src="img/demo_2.gif" width="48%" alt="green_man">
</p>

</div>

&nbsp;

### Introduction
This is a re-implementation of our work "OmniVCus: Feedforward Subject-driven Video Customization with Multimodal Control Conditions" using public datasets and re-trained model based on public codes. In this work, we present a data construction pipeline that can create data pairs and a diffusion Transformer for subject-driven video customization under different control conditions. I will continue to complete this repo. If you find our repo useful, please give it a star ⭐ and consider citing our paper. Thank you :)


<p align="center">
  <img src="img/method_framework.png" alt="pipeline" width="900">
</p>

<p align="center">The overall framework of our OmniVCus</p>

&nbsp;

### News
- **2026.09.01 :** We added a [minimal PyTorch DiT implementation](DiffSynth-Studio/examples/wanvideo/minimal_dit_le_tae.py) demonstrating Lottery Embedding (LE) and Temporally Aligned Embedding (TAE) for mask/depth and camera-pose controls. 🚀
- **2025.12.26 :** Training and testing codes, training data, and pre-trained models have been released. Please feel free to check and try. 🚀
- **2025.12.03 :** The data construction code has been uploaded. I will continue refine and construct this repo. Stay tuned. 💫
- **2025.09.19 :** Our paper has been accepted by NeurIPS 2025. 🎉 🎊
- **2025.06.30 :** Our paper is on [arxiv](https://arxiv.org/abs/2411.14384) now. 🚀
- **2025.06.28 :** Our [project page](https://caiyuanhao1998.github.io/project/OmniVCus/) has been built up. Feel free to check the video generation results on the project page.



&nbsp;

## 1. Data Construction

We implement our data construction pipeline in the folder [`VideoCus-Factory`](https://github.com/caiyuanhao1998/Open-OmniVCus/tree/master/VideoCus-Factory), which can construct the multi-modal control conditions including subjects, depth, mask, motion, etc. We also provide the code in the folder [`Video-Depth-Anything`](https://github.com/caiyuanhao1998/Open-OmniVCus/tree/master/Video-Depth-Anything) for better constructing the video depth condition. Please enter the corresponding subfolders for environment installation and data preparation. The following is an example of constructing from a raw video.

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
      <img src="VideoCus-Factory/img/video_data.gif" width="250" height="140">
    </td>
    <td style="border:0;padding:10px;">
      <img src="VideoCus-Factory/img/entity.png" width="250" height="140">
    </td>
    <td style="border:0;padding:10px;">
      <img src="VideoCus-Factory/img/aug_entity.png"  width="250" height="140">
    </td>
  </tr>

  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Original Video</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Segmented Subject</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Augmented Subject</td>
  </tr>

  <tr>
    <td style="border:0;padding:10px;">
      <img src="VideoCus-Factory/img/depth.gif" width="250" height="140">
    </td>
    <td style="border:0;padding:10px;">
      <img src="VideoCus-Factory/img/mask.gif" width="250" height="140">
    </td>
    <td style="border:0;padding:10px;">
      <img src="VideoCus-Factory/img/flow.gif" width="250" height="140">
    </td>
  </tr>

  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Motion Video</td>
  </tr>

</table>
</p>


For your convenience to do research, we provide our training and testing datasets in our huggingface pages: [[Train Set](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Train)], [[Test Set](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Test)]

In addition, we also provide parts of the original training and testing dataset samples in [Google Drive](https://drive.google.com/drive/folders/1SFlPN053A_DCFBGKVI-5NJtKedkVp1fJ?usp=drive_link). We  construct webpages in the [Google Drive](https://drive.google.com/drive/folders/1SFlPN053A_DCFBGKVI-5NJtKedkVp1fJ?usp=drive_link) for your convenience to browse the data samples as

<p align="center">
  <img src="img/webpage_example.png" alt="pipeline" width="900">
</p>


&nbsp;


## 2. Training and Inference

We re-implement our method in the folder [`DiffSynth-Studio`](https://github.com/caiyuanhao1998/Open-OmniVCus/tree/master/DiffSynth-Studio) based on `Wan2.1-1.3B`, `Wan2.1-14B`, `Wan2.2-14B`, and `VACE` models. We provide our trained models in the [huggingface website](https://huggingface.co/CaiYuanhao/OmniVCus). I write tensor-parallel testing and training code as follow.

· Model Overview

<table width="100%" style="table-layout: fixed;">
  <thead>
    <tr>
      <th style="width:40%; text-align:left;">Model ID</th>
      <th style="width:30%; text-align:center;">Inference</th>
      <th style="width:30%; text-align:center;">Training</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>
        <a href="https://huggingface.co/CaiYuanhao/OmniVCus">
          Wan2.1-OmniVCus-1.3B
        </a>
      </td>
      <td align="center">
        <a href="https://github.com/caiyuanhao1998/Open-OmniVCus/blob/master/DiffSynth-Studio/test_2.1_1.3B.sh">
          code
        </a>
      </td>
      <td align="center">
        <a href="https://github.com/caiyuanhao1998/Open-OmniVCus/blob/master/DiffSynth-Studio/train_2.1_1.3B.sh">
          code
        </a>
      </td>
    </tr>
    <tr>
      <td><a href="https://huggingface.co/CaiYuanhao/OmniVCus/tree/main/Wan2.1-OmniVCus-Fast-14B">Wan2.1-OmniVCus-Fast-14B</a></td>
      <td align="center"><a href="DiffSynth-Studio/test_2.1_fast_14B.sh">code</a></td>
      <td align="center"><a href="DiffSynth-Studio/train_2.1_fast_14B.sh">code</a></td>
    </tr>
    <tr>
      <td>
        <a href="https://huggingface.co/CaiYuanhao/OmniVCus">
          Wan2.1-OmniVCus-14B
        </a>
      </td>
      <td align="center">
        <a href="https://github.com/caiyuanhao1998/Open-OmniVCus/blob/master/DiffSynth-Studio/test_2.1_14B.sh">
          code
        </a>
      </td>
      <td align="center">
        <a href="https://github.com/caiyuanhao1998/Open-OmniVCus/blob/master/DiffSynth-Studio/train_2.1_14B.sh">
          code
        </a>
      </td>
    </tr>
    <tr>
      <td>Wan2.2-OmniVCus-Fast-14B (<a href="https://huggingface.co/CaiYuanhao/OmniVCus/tree/main/Wan2.2-OmniVCus-Fast-14B-high">high</a>, <a href="https://huggingface.co/CaiYuanhao/OmniVCus/tree/main/Wan2.2-OmniVCus-Fast-14B-low">low</a>)</td>
      <td align="center"><a href="DiffSynth-Studio/test_2.2_fast_14B.sh">code</a></td>
      <td align="center"><a href="DiffSynth-Studio/train_2.2_fast_14B_high.sh">high</a>, <a href="DiffSynth-Studio/train_2.2_fast_14B_low.sh">low</a></td>
    </tr>
    <tr>
      <td>
        <a href="https://huggingface.co/CaiYuanhao/OmniVCus">
          Wan2.2-OmniVCus-14B-high
        </a>
      </td>
      <td align="center">
        <a href="https://github.com/caiyuanhao1998/Open-OmniVCus/blob/master/DiffSynth-Studio/test_2.2_14B.sh">
          code
        </a>
      </td>
      <td align="center">
        <a href="https://github.com/caiyuanhao1998/Open-OmniVCus/blob/master/DiffSynth-Studio/train_2.2_14B_high.sh">
          code
        </a>
      </td>
    </tr>
    <tr>
      <td>
        <a href="https://huggingface.co/CaiYuanhao/OmniVCus">
          Wan2.2-OmniVCus-14B-low
        </a>
      </td>
      <td align="center">
        <a href="https://github.com/caiyuanhao1998/Open-OmniVCus/blob/master/DiffSynth-Studio/test_2.2_14B.sh">
          code
        </a>
      </td>
      <td align="center">
        <a href="https://github.com/caiyuanhao1998/Open-OmniVCus/blob/master/DiffSynth-Studio/train_2.2_14B_low.sh">
          code
        </a>
      </td>
    </tr>
  </tbody>
</table>


We compare our OmniVCus with the state-of-the-art method VACE as follow:

### (a) 2.1-1.3B model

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
      <img src="DiffSynth-Studio/gif_demo/1.3B/26.png" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/1.3B/26_depth.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/1.3B/26.gif" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/1.3B/26_our.gif" width="400">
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
      <img src="DiffSynth-Studio/gif_demo/1.3B/32.png" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/1.3B/32_mask.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/1.3B/32.gif" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/1.3B/32_our.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.1-1.3B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.1-1.3B</td>
  </tr>
</table>
</p>



### (b) 2.1-fast-14B model

Both outputs use the same fused Fast DiT, prompt, reference image, and control video,
with six UniPC steps at 15 fps, 49 frames at 832×480, CFG 1, and seed 0.
The left output uses the official VACE adapter before OmniVCus training.
The right output uses the trained OmniVCus adapter.

<table align="center" border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:0;">

  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">(b1) a man holding a piece of paper in his hands as IMG1</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.1_fast/33.png" width="500" alt="Depth 33 reference image"></td>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.1_fast/33_depth.gif" width="500" alt="Depth 33 control video"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.1_fast/33_vace.gif" width="500" alt="Depth 33 with the official VACE adapter"></td>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.1_fast/33_our.gif" width="500" alt="Depth 33 with the trained OmniVCus adapter"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Official VACE (Before OmniVCus Training)</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Wan2.1-OmniVCus-Fast-14B (Ours)</td>
  </tr>

  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">(b2) a boy as in a medical gown and hairnet in a hospital room</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.1_fast/65.png" width="500" alt="Mask 65 reference image"></td>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.1_fast/65_mask.gif" width="500" alt="Mask 65 control video"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.1_fast/65_vace.gif" width="500" alt="Mask 65 with the official VACE adapter"></td>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.1_fast/65_our.gif" width="500" alt="Mask 65 with the trained OmniVCus adapter"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Official VACE (Before OmniVCus Training)</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Wan2.1-OmniVCus-Fast-14B (Ours)</td>
  </tr>
</table>

### (c) 2.1-14B model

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
      <img src="DiffSynth-Studio/gif_demo/14B_2.1/33.png" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.1/33_depth.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.1/33.gif" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.1/33_our.gif" width="400">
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
      <img src="DiffSynth-Studio/gif_demo/14B_2.1/65.png" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.1/65_mask.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.1/65.gif" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.1/65_our.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.1-14B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.1-14B (Ours)</td>
  </tr>
</table>
</p>



### (d) 2.2-fast-14B model

Both outputs use the same fused Fast DiT, prompt, reference image, and control video,
with four Euler steps at 16 fps, 49 frames at 832×480, CFG 1, and seed 0.
The left output uses the official VACE adapter before OmniVCus training.
The right output uses the trained OmniVCus adapter.

<table align="center" border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:0;">

  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">(d1) a girl from picking apples from a tree.</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.2_fast/11.png" width="500" alt="Depth 11 reference image"></td>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.2_fast/11_depth.gif" width="500" alt="Depth 11 control video"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.2_fast/11_vace.gif" width="500" alt="Depth 11 with the official VACE adapter"></td>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.2_fast/11_our.gif" width="500" alt="Depth 11 with the trained OmniVCus adapter"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Official VACE (Before OmniVCus Training)</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Wan2.2-OmniVCus-Fast-14B (Ours)</td>
  </tr>

  <tr>
    <td colspan="2" align="center" style="border:0;padding:6px 10px;font-style:italic;">(d2) a man picking up tomatoes as with chopsticks</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.2_fast/38.png" width="500" alt="Mask 38 reference image"></td>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.2_fast/38_mask.gif" width="500" alt="Mask 38 control video"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.2_fast/38_vace.gif" width="500" alt="Mask 38 with the official VACE adapter"></td>
    <td style="border:0;padding:10px;"><img src="DiffSynth-Studio/gif_demo/14B_2.2_fast/38_our.gif" width="500" alt="Mask 38 with the trained OmniVCus adapter"></td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Official VACE (Before OmniVCus Training)</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Wan2.2-OmniVCus-Fast-14B (Ours)</td>
  </tr>
</table>

### (e) 2.2-14B model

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
      <img src="DiffSynth-Studio/gif_demo/14B_2.2/27.png" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.2/27_depth.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Depth Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.2/27.gif" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.2/27_our.gif" width="400">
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
      <img src="DiffSynth-Studio/gif_demo/14B_2.2/54.png" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.2/54_mask.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Reference Image</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">Mask Video</td>
  </tr>
  <tr>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.2/54.gif" width="400">
    </td>
    <td style="border:0;padding:10px;">
      <img src="DiffSynth-Studio/gif_demo/14B_2.2/54_our.gif" width="400">
    </td>
  </tr>
  <tr>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">VACE-2.2-14B</td>
    <td align="center" style="border:0;padding-top:6px;font-weight:700;">OmniVCus-2.2-14B (Ours)</td>
  </tr>
</table>
</p>



Please enter the subfolder [`DiffSynth-Studio`](https://github.com/caiyuanhao1998/Open-OmniVCus/tree/master/DiffSynth-Studio) for detailed instruction to train and test the models.


&nbsp;

## 3. Citation
```sh
@inproceedings{omnivcus,
  title={OmniVCus: Feedforward Subject-driven Video Customization with Multimodal Control Conditions},
  author={Yuanhao Cai and He Zhang and Xi Chen and Jinbo Xing and Kai Zhang and Yiwei Hu and Yuqian Zhou and Zhifei Zhang and Soo Ye Kim and Tianyu Wang and Yulun Zhang and Xiaokang Yang and Zhe Lin and Alan Yuille},
  booktitle={NeurIPS},
  year={2025}
}
```
&nbsp;

`Acknowledgments:` Our code is built upon and inspired by [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Wan2.2](https://github.com/Wan-Video/Wan2.2), [VACE](https://github.com/ali-vilab/VACE), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [SAM2](https://github.com/facebookresearch/sam2), [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2), [Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything), [CoTracker3](https://github.com/facebookresearch/co-tracker). We thank their solid open-source work.
