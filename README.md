# Recycling stream sorting: a photo classifier trained on TrashNet

**Live demo:** https://recycling-cv.surge.sh - upload a photo and the model classifies it in the browser.

Six material classes - cardboard, glass, metal, paper, plastic, trash - from a
single photo of one item. MobileNetV3-Small fine-tuned by transfer learning,
exported to ONNX and run in the browser, so the demo page needs no server.

**Held-out test accuracy 83.6%, macro F1 0.809** on 379 images
the model never saw, against a 23.5% majority-class baseline.

## Dataset

**TrashNet** - 2,527 images at 512x384, six classes: cardboard 403, glass 501,
metal 410, paper 594, plastic 482, trash 137. Published by Gary Thung as a
Stanford CS229 project (github.com/garythung/trashnet). Downloaded from the
original distribution mirror at
https://huggingface.co/datasets/garythung/trashnet (`dataset-resized.zip`, 42.8 MB).

Split: stratified by class, fixed seed 42 - **1,769 train / 379 validation / 379
test**. The test split was evaluated once, after training, for the numbers below.
`data/split.json` holds the exact index lists.

## Method

- MobileNetV3-Small, ImageNet weights, classifier head replaced with a 6-way
  linear layer (torchvision).
- Phase A (epochs 1-3): backbone frozen, head only, AdamW at 1e-3.
- Phase B (epochs 4-9): last three feature blocks unfrozen, AdamW at 2e-4 with a
  cosine schedule.
- Augmentation: random resized crop (0.65-1.0), horizontal flip, colour jitter.
- Loss: cross-entropy weighted by inverse square root of class frequency, because
  trash has 137 images against paper's 594.
- 9 epochs, about 3.5 minutes total on one CPU core, 224x224 input.

## Results on the held-out test split

| Class | Images | Precision | Recall | F1 |
|---|---|---|---|---|
| cardboard | 61 | 0.868 | 0.967 | 0.915 |
| glass | 75 | 0.862 | 0.747 | 0.800 |
| metal | 61 | 0.806 | 0.885 | 0.844 |
| paper | 89 | 0.871 | 0.831 | 0.851 |
| plastic | 73 | 0.838 | 0.849 | 0.844 |
| trash | 20 | 0.600 | 0.600 | 0.600 |

Accuracy 0.8364 · macro F1 0.8090 · majority-class baseline 0.2348.

### Validation curve (model selection used validation only)

| Epoch | Phase | Train loss | Val loss | Val acc | Val macro F1 |
|---|---|---|---|---|---|
| 1 | A | 1.016 | 0.739 | 71.8% | 0.677 |
| 2 | A | 0.702 | 0.582 | 77.8% | 0.747 |
| 3 | A | 0.560 | 0.564 | 79.4% | 0.765 |
| 4 | B | 0.403 | 0.456 | 85.0% | 0.835 |
| 5 | B | 0.304 | 0.458 | 85.2% | 0.838 |
| 6 | B | 0.238 | 0.467 | 85.2% | 0.833 |
| 7 | B | 0.179 | 0.443 | 84.7% | 0.825 |
| 8 | B | 0.134 | 0.402 | 87.1% | 0.858 |
| 9 | B | 0.098 | 0.403 | 87.3% | 0.866 |

## What it does badly

The most frequent mistakes:

| True class | Predicted | Images |
|---|---|---|
| glass | metal | 11 |
| paper | cardboard | 8 |
| glass | plastic | 7 |
| metal | plastic | 4 |
| paper | trash | 4 |
| plastic | paper | 4 |

1. **`trash` is the weak class** (F1 0.60, recall 0.60). It has 137 images in the
   whole dataset and no visual definition - it is whatever did not fit the other
   five classes, so it shares appearance with all of them. The model mostly
   answers "paper" for it. Any real deployment should drop this class and route
   unclassified items to a manual pick station.
2. **Glass and metal are confused both ways** (glass called metal 11 times,
   metal called glass in the demo's own samples). Both are reflective,
   transparent-ish rigid containers photographed on a white background; the
   shape cue that separates them is exactly what the crop augmentation removes.
3. **Confidence is not calibrated.** Several wrong predictions in the demo sit
   at 45-55% while correct ones reach 99%. A threshold would have to be tuned on
   validation data before this could gate anything automatically.
4. **One object per photo.** The dataset is studio images on white backgrounds.
   A phone photo of a bag of mixed recycling is out of distribution, and the
   model has no detector, so it will still answer with one class.

## Reproduce

```bash
# dataset
curl -L -o data/dataset-resized.zip \
  https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip
unzip -q data/dataset-resized.zip -d data/
# train (budgeted: rerun until it reaches epoch 9)
python src/01_train.py --budget 90
# metrics + confusion matrix on the held-out split
python src/02_evaluate.py
# ONNX export and parity check against PyTorch
python src/03_export_onnx.py
```

Requires torch, torchvision, onnx, onnxruntime (CPU builds are enough).

## The page

`site/index.html` runs the exported model with onnxruntime-web (WASM, single
thread, so it works on a static host without special headers). Upload a photo or
pick one of 12 held-out test images; the top-3 probabilities are drawn in the
browser. Nothing is uploaded: the 6.4 MB model is fetched once and inference
happens in the tab.

## Limitations

- TrashNet is small and studio-shot; it is not a waste-facility camera feed.
- The 6 classes are coarse: real sorting also needs "is it dirty", "is it a
  composite", and item-level detection before any of this matters.
- ONNX export was checked numerically (max absolute difference 3.3e-06 against
  PyTorch, identical argmax), not against a second framework.
