# Notes for paper

## Image Segmentation Using Text and Image Prompts

Original paper: https://arxiv.org/pdf/2112.10003

Useful links:

- https://distill.pub/2018/feature-wise-transformations/

<img src="./clip_seg_structure.png">

### Notes

#### 1. Introduction

- image segmentation requires a model to make a prediction for every pixel
- tested approaches:
  - Zero-shot segmentation by prompt
  - One-shot segmentation by segmentation image
  - referring expression segmentation by complex text queries but seeing all classes during training
- training with a CLIP model as base with a thin conditional segmentation layer on top (a transformer based decorder)

#### 2. Related work

- foundation models: very large, on supersets pretrained models, usable for a wide range of taks
- prefix "a photo of" increases performance

#### 3. CLIP-Seg method

- Using vision transformer based CLIP model with small parameter-efficient transformer decoder
- Decoder:
  - has U-Net-inspired skip connections to the CLIP encoder
  - trained on custom dataset, CLIP encoder untouched
  - has many transformer blocks as extracted CLIP activations
  - generates binary segmentation by applying a linear projection on the tokens of it's transformer (last layer)
  - gets informed about segmentation target by a conditional vector
- CLIP is not trained, but used as a frozen feature extractor
- Used randomized interpolation as a data augmentation strategy during training

#### 3.1 PhraseCut + Visual prompts (PC+)

- using PhraseCut dataset (340,000 phrases with image segmentations) extended through own visual support and negative samples
