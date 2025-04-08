# Notes for paper

## Image Segmentation Using Text and Image Prompts

Original paper: https://arxiv.org/pdf/2112.10003

<img src="clip_seq_structure.png">

### Notes

#### 1. Introduction

- image segmentation requires a model to make a prediction for every pixel
- tested approaches:
  - Zero-shot segmentation by prompt
  - One-shot segmentation by segmentation image
  - referring expression segmentation by complex text queries but seeing all classes during training
- training with a CLIP model as base with a thin conditional segmentation layer on top (a transformer based decorder)

#### 2. Related work

- foundation models: very large on supersets pretrained models usable for a wide range on taks
- prefix "a photo of" increases performance

#### 3. CLIP-Seg method

- Using vision transformer based CLIP model with small parameter-efficient transformer decoder
- Decoder:
  - trained on custom dataset, CLIP encoder untouched
  - has many transformer blocks as extracted CLIP activations
  - generates binary segmentation by applying a linear projection on the tokens of it's transformer (last layer)
  - gets informed about segmentation target by a conditional vector
