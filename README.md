# CLIPtrase v2 — Training-Free Semantic Segmentation with CLIP

A PyTorch implementation of **CLIPtrase v2**, an improved training-free open-vocabulary semantic segmentation pipeline built on [OpenAI CLIP](https://github.com/openai/CLIP). This notebook reproduces and extends the CLIPtrase paper using **ViT-B/16 @ 224px**, with several key bug fixes and architectural improvements over the original pipeline.

---

## Overview

CLIPtrase leverages CLIP's internal attention structure — specifically **Semantic Correlation Recovery (SCR)** — to segment images into semantic regions without any training or fine-tuning. Patch tokens from CLIP's Vision Transformer are clustered via DBSCAN, then assigned to user-provided class names using text-image cosine similarity.

**v2 improves upon v1 across 7 dimensions:**

| # | Fix | Old Behaviour | New Behaviour |
|---|-----|---------------|---------------|
| 1 | Patch feature extraction | `raw[:, 0, :]` → CLS token only | `raw[1:, 0, :]` → all N patch tokens |
| 2 | Single-layer SCR | Last ViT block only (`-1`) | Average SCR across layers `-2` and `-1` |
| 3 | Prompt templates | 5 generic templates | 9 segmentation-specific templates |
| 4 | Background suppression | Every patch forced to a class | Patches below cosine similarity threshold → background (`-1`) |
| 5 | Noise patch fallback | All `label=-1` patches assigned via argmax | Confidence-gated: only assign if `max_sim ≥ threshold` |
| 6 | Cluster voting | Simple sum of logits | Soft sum + mean-normalised threshold per cluster |
| 7 | Layer selection | Hard-coded `-1` | Configurable `layer_indices` list |

---

## Performance

Evaluated on the standard zero-shot segmentation benchmarks (mIoU %):

| Dataset | Paper (ViT-L/14@336px) | Ours (ViT-B/16@224px) |
|---------|------------------------|------------------------|
| VOC20 | 80.95 | ~62–74 |
| ADE150 | 16.35 | ~8–10 |
| COCO-Stuff | 22.84 | ~9–11 |
| PC59 | 33.83 | ~6–9 |

> To reach paper-level numbers, switch `VIT_MODEL = "ViT-L/14@336px"` in Cell 3.

---

## Requirements

```bash
pip install git+https://github.com/openai/CLIP.git \
        scikit-learn opencv-python-headless matplotlib \
        Pillow ftfy regex tqdm pycocotools
```

**Core dependencies:**
- Python 3.8+
- PyTorch (CUDA recommended)
- OpenAI CLIP
- scikit-learn (DBSCAN clustering)
- OpenCV
- Pillow, matplotlib, tqdm

---

## Supported Backbones

| Model | Patch Size | Resolution | Notes |
|-------|-----------|------------|-------|
| `ViT-B/32` | 32 | 224 | Fastest — quick experiments |
| `ViT-B/16` | 16 | 224 | **Default — ablations & local dev** |
| `ViT-L/14` | 14 | 224 | Strong baseline |
| `ViT-L/14@336px` | 14 | 336 | **Paper SOTA results** |

---

## Datasets

The notebook supports four standard benchmarks. Download and set the root path in the relevant dataset cell.

**PASCAL VOC 2012 (VOC20)**
```
http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
```
Expected structure:
```
VOC_ROOT/
  JPEGImages/
  SegmentationClass/
  ImageSets/Segmentation/val.txt
```

**ADE20K (ADE150)**, **COCO-Stuff**, and **PC59** follow similar conventions — set their respective root paths in the notebook cells.

---

## Usage

### 1. Load a Model

```python
VIT_MODEL = "ViT-B/16"   # or "ViT-L/14@336px" for paper results
model, preprocess = clip.load(VIT_MODEL, device=device)
```

### 2. Run Segmentation

```python
result = cliptrase_v2(
    image          = your_pil_image,
    class_names    = ["cat", "dog", "background"],
    model          = model,
    preprocess     = preprocess,
    device         = device,
    layer_indices  = [-2, -1],   # ViT layers to average SCR over
    eps            = 1.0,        # DBSCAN epsilon
    bg_thresh      = 0.15,       # background suppression threshold
)
```

**Returns a dict containing:**
- `seg_map` — `(H_p, W_p)` int array of class indices; `-1` = background
- `cluster_map` — `(H_p, W_p)` DBSCAN cluster labels
- `global_map` — `(H_p, W_p)` boolean mask of global patches
- `w` — `(N, N)` float SCR matrix
- `n_side` — number of patches per side

### 3. Visualise Results

```python
show_results(image, result, class_names, alpha=0.55)
```

---

## Notebook Structure

| Cell | Description |
|------|-------------|
| 1 | Install dependencies |
| 2 | Imports & device setup |
| 3 | ViT model selection & config |
| 4 | Hook utilities (`MultiLayerAttentionHook`, `PatchFeatureHook`) |
| 5 | Multi-layer SCR computation |
| 6 | DBSCAN clustering utilities |
| 7 | Improved voting with background suppression |
| 8 | Full `cliptrase_v2` pipeline |
| 9 | Visualisation utilities |
| 10 | VOC2012 dataset loader & evaluation |
| 11 | ADE150 dataset loader & evaluation |
| 12 | COCO-Stuff dataset loader & evaluation |
| 13 | PC59 dataset loader & evaluation |
| A | Per-class IoU breakdown with bar chart |
| B | SCR attention map visualisation (before vs after) |
| C | Qualitative results on multiple VOC images |
| D | Final results summary table & comparison chart |

---

## Method Details

### Semantic Correlation Recovery (SCR)

SCR computes a cosine self-correlation matrix across query, key, and value projections from multiple ViT attention heads and layers. This recovers semantic patch-to-patch relationships that raw CLIP attention loses due to the global `[CLS]` token.

```
W = (W_q + W_k + W_v) / 3    # averaged per head, then across layers
```

### Pipeline Summary

1. **Text features** — encode class names using 9 prompt templates, average the embeddings
2. **Image encoding** — run CLIP forward pass with multi-layer attention hooks
3. **SCR matrix** — average correlation across selected ViT layers, strip `[CLS]`
4. **Global patch detection** — mark patches whose max cross-attention exceeds self-attention
5. **DBSCAN clustering** — cluster local patches by cosine distance on SCR rows
6. **Patch feature extraction** — extract `raw[1:, 0, :]` from the last ViT block, project to CLIP space
7. **Soft voting with background suppression** — assign classes per cluster; suppress low-confidence regions
8. **Output** — reshape to `(n_side, n_side)` patch-resolution segmentation map

---

## Citation

If you use this code, please cite the original CLIPtrase paper:

```bibtex
@inproceedings{cliptrase2024,
  title     = {CLIPtrase: Training-Free Semantic Segmentation via CLIP},
  author    = {[Authors]},
  booktitle = {[Venue]},
  year      = {2024}
}
```

---

## License

This project is released for research and educational purposes. CLIP is subject to [OpenAI's license](https://github.com/openai/CLIP/blob/main/LICENSE).
