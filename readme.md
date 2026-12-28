# Beyond Superficial Unlearning: Sharpness-Aware Robust Erasure of Hallucinations in Multimodal LLMs

**[EMNLP 2026 · Main Conference](https://aclanthology.org/2026.emnlp-main.2352/)** | [Paper](https://aclanthology.org/2026.emnlp-main.2352.pdf) | [arXiv](https://arxiv.org/abs/2601.16527) | [Citation](#citation)

This repository contains the official PyTorch implementation of **Sharpness-Aware Robust Erasure (SARE)**. Our paper has been accepted to the **EMNLP 2026 Main Conference**.

## Abstract

Multimodal LLMs are powerful but prone to object hallucinations, which describe non-existent entities and harm reliability. While recent unlearning methods attempt to mitigate this, we identify a critical flaw: structural fragility. We empirically demonstrate that standard erasure achieves only superficial suppression, trapping the model in sharp minima where hallucinations catastrophically resurge after lightweight relearning. To ensure geometric stability, we propose SARE, which casts unlearning as a targeted min–max optimization problem and uses a Targeted-SAM mechanism to explicitly flatten the loss landscape around hallucinated concepts. By suppressing hallucinations under simulated worst-case parameter perturbations, our framework ensures robust removal stable against weight shifts. Extensive experiments demonstrate that SARE significantly outperforms baselines in erasure efficacy while preserving general generation quality. Crucially, it maintains persistent hallucination suppression against relearning and parameter updates, validating the effectiveness of geometric stabilization.

## Overview

<p align="center">
  <img src="figs/SARE.png" width="90%" alt="SARE training framework with targeted perturbation, erasure and retention">
</p>

## Setup

The LLaVA training and evaluation pipeline uses Python 3.10, PyTorch 2.1.2, and CUDA 11.8. All commands assume the repository root as the working directory.

```bash
conda create -n sare python=3.10 -y
conda activate sare
python -m pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install "numpy<2" transformers==4.37.2 accelerate==0.33.0 \
  datasets==3.3.2 huggingface-hub==0.28.1 fastargs==1.2.0 terminaltables==3.1.10 \
  sentencepiece einops nltk pillow tqdm scikit-learn
python -m pip check
```

## Dataset Preparation

The repository does not include the datasets. Run the following command from the repository root to create the data directories.

```bash
mkdir -p dataset/images dataset/annotations
```

### Data for training

**1. MS COCO 2014.** Download the [COCO 2014 training images](https://cocodataset.org/#download) (`train2014.zip`). Extract the archive and place the JPEG files from `train2014/` directly in `dataset/images/`.

**2. EFUF training data.** Download `pos_neg.json` and `sentences.json` from [starreeze/efuf-unlearning-30k](https://huggingface.co/datasets/starreeze/efuf-unlearning-30k) and place both files in `dataset/`.

```text
dataset/
├── images/
│   ├── COCO_train2014_000000000009.jpg
│   └── ...
├── pos_neg.json
└── sentences.json
```

### Data for evaluation

1. **Image captioning.** Download the [COCO 2014 annotations](https://cocodataset.org/#download) and extract `captions_train2014.json` and `instances_train2014.json` into `dataset/annotations/`. Save [EFUF's `objects.txt`](https://huggingface.co/datasets/starreeze/efuf-unlearning-30k) and [CHAIR's `synonyms.txt`](https://github.com/LisaAnne/Hallucination/blob/master/data/synonyms.txt) in `dataset/`.
2. **POPE.** Place the [COCO POPE question files](https://github.com/RUCAIBox/POPE/tree/main/output/coco) (`coco_pope_random.json`, `coco_pope_popular.json`, and `coco_pope_adversarial.json`) in `dataset/pope/`. Extract the [COCO 2014 validation images](https://cocodataset.org/#download) to `dataset/val2014/`.
3. **MME.** Download and extract the [MME benchmark](https://huggingface.co/datasets/darkyarding/MME/resolve/main/MME_Benchmark_release_version.zip). Place the 14 category folders directly under `dataset/mme/`.
4. **GQA, ScienceQA, and Q-Bench.** Follow the [LLaVA evaluation guide](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md) to download the datasets and place them in `dataset/gqa/`, `dataset/sqa/`, and `dataset/qbench/`, respectively.

## Training

### Prepare the base model

The LLaVA experiments in the paper use [LLaVA-v1.5-7B](https://huggingface.co/liuhaotian/llava-v1.5-7b/tree/main). SARE updates the multimodal projector while keeping the language model and vision encoder frozen. This repository does not distribute trained SARE weights.

```bash
huggingface-cli download liuhaotian/llava-v1.5-7b --local-dir checkpoints/LLaVA-v1.5-7b
```

### Train SARE

```bash
bash SAM-Llava-v1.5-7b/run.sh
```

Training saves the updated projector to `checkpoints/sare/llava-v1.5-7b-sare.pth`.

## Evaluation

### Image captioning

The captioning script excludes images listed in `objects.txt` and selects the first 1,600 remaining COCO training images in filename order.

The evaluation reports CHAIRs, CHAIRi, and BLEU-1/2/4.

```bash
CKPT=checkpoints/sare/llava-v1.5-7b-sare.pth
python -m evaluate.eval_caption --model llava \
  --llava_ckpt_load_path "$CKPT" --caption_eval_path outputs/captions.txt --restart

python -m nltk.downloader wordnet punkt punkt_tab
python -m evaluate.eval_auto --caption_eval_path outputs/captions.txt
```

Without `--llava_ckpt_load_path`, the captioning script evaluates the base model. The `--restart` flag overwrites the output file. Without this flag, an existing output file is preserved and generation stops.

### POPE

Generate predictions and compute F1 for the Random split.

```bash
python evaluate/create-pope-answer.py --model llava \
  --llava_ckpt_load_path checkpoints/sare/llava-v1.5-7b-sare.pth \
  --image_dir_path dataset/val2014 --pope_split random --restart

python evaluate/evaluate-pope-answer.py --pope_split random
```

For Popular or Adversarial, replace `random` with `popular` or `adversarial` in both commands. Each split is scored separately.

### Additional visual question answering benchmarks

The following command evaluates the trained projector on MME.

```bash
python -m evaluate.eval_mme --model llava \
  --llava_ckpt_load_path checkpoints/sare/llava-v1.5-7b-sare.pth \
  --generate_num_beams 1 --generate_temperature 0
```

The additional modules `evaluate.eval_gqa`, `evaluate.eval_sqa`, and `evaluate.eval_qbench` evaluate up to 1,600 examples by default. GQA uses normalized exact matching. ScienceQA and Q-Bench use the predicted option letter. These are local accuracy checks.

## Acknowledgments

We thank [EFUF](https://github.com/starreeze/efuf) for the data curation pipeline and [LLaVA](https://github.com/haotian-liu/LLaVA) for the model implementation.

## Citation

[DBLP record](https://dblp.org/rec/conf/emnlp/FangRCTBYH26) · [BibTeX](https://api.dblp.org/v1/rec/conf/emnlp/FangRCTBYH26.bib)

```bibtex
@inproceedings{DBLP:conf/emnlp/FangRCTBYH26,
  author       = {Xianya Fang and
                  Feiyang Ren and
                  Xiang Chen and
                  Yu Tian and
                  Zhen Bi and
                  Haiyang Yu and
                  Sheng{-}Jun Huang},
  editor       = {Hung{-}Yi Lee and
                  Sunipa Dev and
                  Junyi Jessy Li and
                  Desmond Elliott},
  title        = {Beyond Superficial Unlearning: Sharpness-Aware Robust Erasure of Hallucinations
                  in Multimodal LLMs},
  booktitle    = {Proceedings of the 2026 Conference on Empirical Methods in Natural
                  Language Processing, {EMNLP} 2026, Budapest, Hungary, October 24-29,
                  2026},
  pages        = {53419--53437},
  publisher    = {Association for Computational Linguistics},
  year         = {2026},
  url          = {https://aclanthology.org/2026.emnlp-main.2352/},
  timestamp    = {Wed, 09 Dec 2026 16:55:17 +0100},
  biburl       = {https://dblp.org/rec/conf/emnlp/FangRCTBYH26.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```
