<h1 align="center">RGBX-R1</h1>

<p align="center">
  <strong>Visual Modality CoT Guided Reinforcement Learning for Multimodal Grounding</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI-2027-2072b8" alt="AAAI 2027">
  <a href="https://arxiv.org/abs/2602.00504">
    <img src="https://img.shields.io/badge/arXiv-2602.00504-b31b1b" alt="arXiv 2602.00504">
  </a>
  <img src="https://img.shields.io/badge/Dataset-RGBX--Grounding-2ea44f" alt="RGBX-Grounding Dataset">
</p>

<p align="center">
  Jiahe Wu, Bing Cao<sup>*</sup>, Dongdong Li, and Pengfei Zhu<sup>*</sup>
</p>

<p align="center">
  <em>* Corresponding authors</em>
</p>

## Overview

RGBX-R1 helps multimodal large language models locate targets across RGB, thermal infrared, depth, and event images. Given paired RGB and X reference images, the model follows the same target across a sequence of search images and predicts one bounding box per image. **RGBX-Grounding** evaluates this task using samples built from five RGB-X tracking datasets.

RGBX-R1 builds **Visual Modality Chain-of-Thought (VM-CoT)** supervision with an **Understand–Associate–Validate** strategy. The model first identifies the target in RGB, then associates it with evidence in the X modality, and finally validates its location across the search images. Training starts with VM-CoT-supervised **Cold-Start SFT** and continues with GRPO-based **Spatio-Temporal RFT**, using the **MuST** reward to reinforce modality understanding and localization.

![RGBX-R1 framework showing dataset construction, VM-CoT generation, cold-start SFT, and spatio-temporal RFT](assets/figure-2.png)

*Figure 2 · Overview of the RGBX-R1 framework.*

![RGBX-R1-7B reasoning and predicted boxes for thermal infrared, event, and depth examples](assets/figure-5.png)

*Figure 5 · RGBX-R1-7B examples across thermal infrared, event, and depth. Green marks the reference target, orange marks ground truth, and purple marks the prediction.*

## Citation

Please cite the [arXiv preprint](https://arxiv.org/abs/2602.00504):

```bibtex
@misc{wu2026rgbxr1,
  title         = {{RGBX-R1}: Visual Modality Chain-of-Thought Guided Reinforcement Learning for Multimodal Grounding},
  author        = {Wu, Jiahe and Cao, Bing and Wang, Qilong and Hu, Qinghua and Li, Dongdong and Zhu, Pengfei},
  year          = {2026},
  eprint        = {2602.00504},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2602.00504}
}
```

## Code

Coming soon!
