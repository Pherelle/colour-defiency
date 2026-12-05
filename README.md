# Color Vision Deficiency and Facial Emotion Representation in Vision Models

This repository contains the code for a Master's thesis investigating whether a network
trained with reduced color information represents facial emotions differently from a
network trained with full color vision. The study uses a 2 x 2 design: 2 architectures
(ResNet-50, ViT-B/16) x 2 training objectives (ImageNet image classification, CLIP
semi-supervised image-text contrastive alignment). Each of the 4 resulting configurations
is trained under 4 simulations of color vision (trichromat, red-green, yellow-blue,
monochromat), giving 16 frozen networks in total. All 16 networks were trained by the
supervisor; this repository only evaluates them.

## Requirements

- Python 3.10 (tested with 3.10.22).
- Install the exact package versions used for this project:

  ```bash
  pip install -r requirements.txt
  ```

  `requirements.txt` was generated from the `torch_env` conda environment and pins every
  package actually imported by the notebooks (PyTorch, torchvision, timm, open_clip,
  scikit-learn, OpenCV, captum, etc.).
- A CUDA GPU is not required (every notebook falls back to CPU) but is strongly
  recommended for notebooks 03-16, which run 12 to 16 networks over 500 to 10,000 images.

## Data

- Dataset: AffectNet-HQ (`Piro17/affectnethq`), a third-party copy of AffectNet
  (Mollahosseini et al., 2017), loaded from Hugging Face.
- No manual download is needed: notebook `01_dataset_construction.ipynb` downloads the
  dataset automatically on first run (via the `datasets` library) and caches it locally.
- That notebook also builds `data/dataset_manifest.csv` and exports the working image
  set to `emotion_dataset/`; every later notebook reads these two outputs, not the raw
  Hugging Face dataset.

## Model checkpoints

The 16 checkpoints (plus two second training runs of the ImageNet ViT-B/16, used only in
notebook 05) were trained by the supervisor and are **not included in this repository**
and must be placed under `Model/` with the following structure before running notebooks
03 and later:

```
Model/
├── imagenet/
│   ├── resnet50/
│   │   ├── trichromat/checkpoint.pth.tar
│   │   ├── dichromat_red-green/checkpoint.pth.tar
│   │   ├── dichromat_yellow-blue/checkpoint.pth.tar
│   │   └── monochromat/checkpoint.pth.tar
│   └── vit_b16/
│       ├── trichromat/checkpoint.pth
│       ├── dichromat_red-green/checkpoint.pth
│       ├── dichromat_yellow-blue/checkpoint.pth
│       ├── dichromat_yellow-blue-instance02/checkpoint.pth   # second training run, notebook 05 only
│       ├── monochromat/checkpoint.pth
│       └── monochromat-instance02/checkpoint.pth             # second training run, notebook 05 only
└── clip/
    └── clip/
        ├── RN50/
        │   ├── trichromat/epoch_90.pt
        │   ├── dichromat_red-green/epoch_90.pt
        │   ├── dichromat_yellow-blue/epoch_90.pt
        │   └── monochromat/epoch_90.pt
        └── ViT-B-16/
            ├── trichromat/epoch_90.pt
            ├── dichromat_red-green/epoch_90.pt
            ├── dichromat_yellow-blue/epoch_90.pt
            └── monochromat/epoch_90.pt
```

Note the file extension differs by checkpoint type: `.pth.tar` for the ImageNet ResNet50
checkpoints, `.pth` for the ImageNet ViT-B/16 checkpoints, `.pt` for the CLIP checkpoints.

## What is not in this repository

- The AffectNet images themselves: they are downloaded automatically from Hugging Face
  (see Data above) and are not redistributed here, under the license of the original
  dataset.
- The model checkpoints (see Model checkpoints above).
- All generated folders, rebuilt by the notebooks on first run: `emotion_dataset/`,
  `emotion_dataset_conditions/`, `features/`, `features_probe/`, `features_probe_layers/`,
  `features_layers_v2/`. These, together with `Model/`, are listed in `.gitignore`.

## Project path

Every notebook defines the project root near the top of its first configuration cell:

```python
PROJECT_DIR = Path(r"C:\path\to\colour-defiency")
```

Before running any notebook, edit this line in **each** notebook to point at your own
clone of this repository. All other paths (data, `Model/`, `features*/`, `results/`) are
built from `PROJECT_DIR`.

## Notebooks: order, inputs, outputs

Run in this order. Notebook 01 must run first; after that, 02 is only needed for
notebook 03, and 04/05 feed most of the later notebooks. There is no notebook 11.

| # | Notebook | What it does | Reads | Writes |
|---|---|---|---|---|
| 01 | `01_dataset_construction` | Downloads AffectNet-HQ, filters it to 5 emotions and builds the balanced image set and manifest. | AffectNet-HQ (Hugging Face, automatic) | `data/dataset_manifest.csv`, `emotion_dataset/<emotion>/*.png` |
| 02 | `02_colour_condition_images` | Renders the 500-image RSA subset in all 4 color conditions. | `data/dataset_manifest.csv` (01) | `emotion_dataset_conditions/<condition>/<emotion>/*.png` |
| 03 | `03_rsa_emotion_structure` | RSA between 12 networks: ImageNet ResNet-50 and the 8 CLIP networks (the ImageNet ViT-B/16 is not included). | `emotion_dataset_conditions/` (02), `Model/imagenet`, `Model/clip` | `features/*.pkl`, `results/rsa_12/*` |
| 04 | `04_linear_probing_final_layer` | Linear probe on the final-layer features of the 12 networks (color images for every network). | `data/dataset_manifest.csv` (01), `Model/imagenet`, `Model/clip` | `features_probe/*.npz`, `results/probing/*` |
| 05 | `05_layerwise_probing_imagenet` | Linear probe at 4 depths of ImageNet ResNet50 and ViT-B/16, with McNemar tests and the instance01-vs-instance02 check. | `data/dataset_manifest.csv` (01), `Model/imagenet` | `features_probe_layers/*.npz`, `results/probing_layers/*` |
| 06 | `06_zero_shot_clip` | Zero-shot emotion classification with the 8 CLIP networks, no classifier trained. | `features_probe/clip_*.npz` (04), `Model/clip` | `results/zeroshot/*` |
| 07 | `07_layerwise_probing_clip` | Linear probe at 4 depths of CLIP RN50/ViT-B-16, with McNemar tests. | `data/dataset_manifest.csv` (01), `Model/clip` | `features_probe_layers/CLIP-*__*.npz`, `results/probing_layers/probing_layers_clip.*`, `mcnemar_clip_layers.csv` |
| 08 | `08_per_emotion_colour_effect` | Tests whether color still matters for the easiest emotion (happy), per network, with McNemar tests. | `features_probe/` (04), `features_probe_layers/` (05) | `results/happy_test/*` |
| 09 | `09_network_similarity_cka` | Linear CKA similarity between all 16 networks (plus robustness checks). | `features_probe/` (04), `features_probe_layers/` (05) | `results/network_similarity/*` |
| 10 | `10_consistent_errors` | Finds images most of the 16 networks misclassify the same way. | `data/dataset_manifest.csv` (01), `features_probe/` (04), `features_probe_layers/` (05) | `results/consistent_errors/*` |
| 12 | `12_gradcam_maps` | Grad-CAM attention maps for the 16 networks, on selected single faces and averaged over faces per emotion. | `features_probe/`, `features_probe_layers/`, `Model/`, `data/dataset_manifest.csv` | `results/attention_maps/*` |
| 13 | `13_rsa_vs_cka` | Compares RSA and linear CKA on the same 16 networks, to check the two methods agree. | `features_probe/`, `features_probe_layers/`, `results/network_similarity/cka_16_networks.csv` (09) | `results/rsa_vs_cka/*` |
| 14 | `14_attribution_methods` | Compares Grad-CAM with Occlusion and Integrated Gradients on the same 9 faces as notebook 12. | `features_probe/`, `features_probe_layers/`, `Model/`, `data/dataset_manifest.csv` | `results/attribution_methods/*` |
| 15 | `15_confidence` | Mean probability given to the correct emotion (confidence), with Wilcoxon tests. | `features_probe/` (04), `features_probe_layers/` (05) | `results/confidence/*` |
| 16 | `16_layerwise_own_condition_input` | Repeats the layer-wise probing with comparable feature sizes across layers and architectures. The `APPLY_CVD` switch controls the input: `True` feeds each network images in its own color condition, `False` feeds the original color images, as in notebooks 04 to 15. | `data/dataset_manifest.csv` (01), `Model/imagenet`, `Model/clip` | `features_layers_v2/<tag>/*.npz`, `results/layerwise_v2/<tag>/*` |

## Outputs and the thesis figures/tables

| Notebook | Output | Thesis figure/table |
|---|---|---|
| 02 | one example image in all 4 conditions | [Fig. 4.x] |
| 03 | `RSA_pearson.png`, `RSA_cosine.png` (5x5 grids) | [Fig. 5.x] |
| 03 | `rsa_condition_comparison.csv` | [Table 5.x] |
| 04 | `probing_accuracy.png` | [Fig. 5.x] |
| 04 | `confusion_best.png`, `confusion_all_12.png` | [Fig. 5.x] |
| 05 | `probing_layers_combined.png` | [Fig. 5.x] |
| 05 | `mcnemar_layers.csv` | [Table 5.x] |
| 06 | `zeroshot_accuracy.png` | [Fig. 5.x] |
| 07 | `probing_layers_clip.png` | [Fig. 5.x] |
| 08 | `happy_recall_16.png` | [Fig. 5.x] |
| 08 | `per_emotion_colour_effect_16.csv` | [Table 5.x] |
| 09 | `cka_16_networks.png` | [Fig. 5.x] |
| 10 | `consistent_errors_<emotion>.png` | [Fig. 5.x] |
| 12 | `gradcam_mean_<emotion>.png` | [Fig. 5.x] |
| 12 | `gradcam_upper_lower.png` | [Fig. 5.x] |
| 13 | `rsa_vs_cka_scatter.png` | [Fig. 5.x] |
| 13 | `rsa_vs_cka_to_trichromat.png` | [Fig. 5.x] |
| 14 | `attribution_<image>_<emotion>.png` | [Fig. 5.x] |
| 14 | `method_agreement_summary.csv` | [Table 5.x] |
| 15 | `confidence_per_network.png` | [Fig. 5.x] |
| 15 | `confidence_per_emotion.png` | [Fig. 5.x] |
| 16 | `layerwise_v2_imagenet.png`, `layerwise_v2_clip.png` | [Fig. 5.x] |
| 16 | `check_colour_input.csv` | [Table 5.x] |
