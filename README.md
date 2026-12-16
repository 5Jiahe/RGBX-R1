<h1 align="center">RGBX-R1: Visual Modality CoT Guided Reinforcement Learning for Multimodal Grounding</h1>

<p align="center">
  <a href="https://github.com/5Jiahe/RGBX-R1"><img src="https://img.shields.io/badge/AAAI-2027-2072b8" alt="AAAI 2027"></a>
  <a href="https://arxiv.org/abs/2602.00504"><img src="https://img.shields.io/badge/arXiv-2602.00504-b31b1b" alt="arXiv 2602.00504"></a>
  <a href="https://github.com/5Jiahe/RGBX-R1"><img src="https://img.shields.io/badge/Dataset-RGBX--Grounding-2ea44f" alt="RGBX-Grounding Dataset"></a>
</p>

<p align="center">
  Jiahe Wu, Bing Cao<sup>*</sup>, Dongdong Li, and Pengfei Zhu<sup>*</sup>
</p>

## Overview

RGBX-R1 helps multimodal large language models locate targets across RGB, thermal infrared, depth, and event images. Given paired RGB and X reference images, the model follows the same target across a sequence of search images and predicts one bounding box per image. **RGBX-Grounding** evaluates this task using samples built from five RGB-X tracking datasets. Training starts with VM-CoT-supervised **Cold-Start Supervised Fine-Tuning (CS-SFT)** and continues with GRPO-based **Spatio-Temporal Reinforcement Fine-Tuning (ST-RFT)**, using the **MuST** reward to reinforce modality understanding and localization.

<p align="center">
  <img src="assets/figure-2.png" width="680" alt="RGBX-R1 framework">
</p>
<p align="center"><em>Figure 2 · Overview of the RGBX-R1 framework.</em></p>

RGBX-R1 builds **Visual Modality Chain-of-Thought (VM-CoT)** supervision with an **Understand–Associate–Validate** strategy. The model first identifies the target in RGB, then associates it with evidence in the X modality, and finally validates its location across the search images.

<p align="center">
  <img src="assets/figure-5.png" width="680" alt="RGBX-R1-7B reasoning examples">
</p>
<p align="center"><em>Figure 5 · RGBX-R1-7B reasoning examples.</em></p>


## Code

### Setup

Use Python 3.10+ with CUDA-enabled PyTorch and torchvision.

```bash
pip install -r requirements.txt
```

### Data and models

We thank the teams behind [LasHeR](https://github.com/BUGPLEASEOUT/LasHeR), [RGBT234](https://github.com/mmic-lcl/Datasets-and-benchmark-code/blob/main/index.html), [DepthTrack](https://github.com/xiaozai/DeT), [VOT-RGBD2022](https://github.com/votchallenge/toolkit/blob/master/vot/stack/vot2022/rgbd.yaml), and [VisEvent](https://github.com/wangxiao5791509/VisEvent_SOT_Benchmark) for releasing the datasets used to build **RGBX-Grounding**.

Configure paths through environment variables or use the defaults in `run.sh`.

| Resource | Environment variable |
|---|---|
| Qwen2.5-VL-7B-Instruct | `BASE` |
| BERT for semantic similarity | `BERT_MODEL` |
| CS-SFT and ST-RFT annotations | `SFT_DATA`, `GRPO_DATA` |
| RGB-X image root | `IMAGE_ROOT` |
| Evaluation JSON file or directory | `EVAL_DATA` |

Each annotation file contains a JSON array of samples with `name`, `data_source`, `path`, and `groundtruth`. The `path` list starts with the RGB-X template pair, followed by one to three search pairs. Use relative paths with frame numbers. Each image has a corresponding `[x, y, width, height]` box in original-image pixels. Training annotations store VM-CoT text in `process`.

### VM-CoT generation (optional)

The default local backend uses local model, Qwen2.5-VL-32B-Instruct, to describe the target, associate cues across modalities, and verify its location in the search images.

```bash
bash run.sh generate
```

Generation reads `GRPO_DATA` by default and saves complete annotations to `data/vm_cot.json`. Set `VMCOT_INPUT` and `VMCOT_OUTPUT` to customize these paths. Rerun the command to resume.

You can also generate VM-CoT with an API-hosted vision model. Implement `call_api` in `generation/backends.py` to return `(text, truncated)`, then run `bash run.sh generate --backend api`.

### Training

Run the stages in order. Training uses 8 GPUs by default. If you use the generated annotations for CS-SFT, export `SFT_DATA=data/vm_cot.json` before running both stages.

#### Stage 1 · CS-SFT

CS-SFT trains a LoRA adapter on reasoning and direct localization examples. Reasoning examples include a `<think>` section. Both formats place the predicted boxes in `<answer>`. When the modality is unknown, the response begins with `<modality>`.

```bash
bash run.sh CS-SFT runs/cs-sft
```

#### Stage 2 · ST-RFT

ST-RFT loads the final CS-SFT adapter and uses GRPO to sample and score multiple responses per prompt. The rewards cover spatial accuracy, modality identification and reasoning, and response format. Keep the CS-SFT annotation file available for adapter validation.

```bash
bash run.sh ST-RFT runs/st-rft
```

To resume ST-RFT, use `bash run.sh resume-ST-RFT runs/st-rft`.

### Evaluation

The default mode, `m_k_wo_cot`, supplies the modality and requests boxes directly. Set `EVAL_MODE` to `m_k` for reasoning, `m_u` for unknown-modality reasoning, or `m_u_wo_cot` for direct localization with an unknown modality. Set `LASHER_ROOT` if LaSHeR templates are stored separately.

```bash
bash run.sh eval runs/eval
```

To evaluate another adapter, append its directory to the command. `runs/eval/summary.json` reports results for each dataset and overall.

- **Format pass rate** measures the fraction of responses that follow the requested structure and provide the expected number of boxes.
- **IoU@0.5** measures the fraction of search images whose predicted box overlaps the ground truth with an IoU of at least 0.5.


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
