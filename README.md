# Colour Deficiency

Master's thesis, Data Science, JLU Gießen. Supervised by Arash Akbarinia.

## Research question

**Main question:** Does the reduction of colour information affect the representation of facial emotions in vision models?

**Sub-questions:**
- a) How much emotional information remains available when colour information is altered?
- b) Which emotions are most affected by simulated colour vision deficiency (CVD)?
- c) Does the internal representation of emotions change when chromatic information is reduced?

## Setup

- **Dataset:** AffectNet-HQ, 5 emotions (angry, fear, happy, sad, surprise).
- **Colour conditions:** trichromat, red-green, yellow-blue, monochromat (simulated CVD).
- **Models:** ResNet50 and ViT-B/16 (ImageNet-trained), CLIP RN50 and CLIP ViT-B/16 — each trained/evaluated under the 4 colour conditions above.
- **Methods:** representational similarity analysis (RSA), linear probing (last layer and layer-wise), zero-shot CLIP, McNemar significance tests.

## Notebooks

Run in order:

1. **`01_dataset_affectnet.ipynb`** — builds the AffectNet-HQ dataset and manifest.
2. **`02_cvd_simulation.ipynb`** — simulates colour vision deficiencies (red-green, yellow-blue, monochromat) on the dataset.
3. **`03_RSA_12.ipynb`** — representational similarity analysis comparing the trichromat condition to each degraded condition, across architectures.
4. **`04_linear_probing.ipynb`** — linear probing on the last layer per colour condition (decoding accuracy, confusion matrices).
5. **`05_layerwise_probing.ipynb`** — layer-wise linear probing on ImageNet ResNet50 / ViT-B/16, extracting features per layer and per colour condition.
6. **`06_zero_shot_clip.ipynb`** — zero-shot emotion classification with CLIP.
7. **`07_layerwise_probing_clip.ipynb`** — layer-wise linear probing on CLIP RN50 / CLIP ViT-B/16, with McNemar tests comparing trichromat vs each CVD condition.


## Environment

```
conda create -n torch_env python=3.10
conda activate torch_env
pip install -r requirements.txt
```
