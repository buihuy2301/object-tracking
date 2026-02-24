# Object Tracking – Traditional Computer Vision

## Project Overview

This project implements and experimentally evaluates traditional image processing algorithms for object detection.

Current implementation:
- Color-based Segmentation (HSV thresholding)

Evaluation dimensions:
- Theoretical complexity (Big-O)
- Empirical runtime
- Detection quality
- Success / failure case analysis

---
## Project Structure

```
.
├── color_segmentation.py     # Color-based segmentation
├── setup_data.py             # Download COCO val2017
├── pyproject.toml
├── uv.lock
└── val2017/                  # Dataset (after setup)
```
---
## Environment Setup (using uv)
Install uv (if not installed):
```
pip install uv
```

Create virtual environment & install dependencies:
```
uv venv
uv sync
```
---

## Dataset Setup

Download and extract COCO val2017:
```
uv run python setup_data.py
```
This will:
- Download `val2017.zip`
- Extract to `val2017/`
- Remove zip file

---

##  Run Detection

```
uv run python color_segmentation.py
```

Output:
- Bounding boxes drawn on images
- Binary masks
- Console runtime report

Output directory:
```
output/
```
---
## Algorithm: Color-Based Segmentation

### Pipeline

1. Convert BGR → HSV
2. Apply color threshold
3. Morphological opening & closing
4. Extract largest contour
5. Return bounding box + mask + runtime

### Time Complexity

For image size H × W:

- Color conversion: O(HW)
- Thresholding: O(HW)
- Morphology: O(HW)
- Contour extraction: O(HW)

Total: **O(HW)**

Memory complexity: **O(HW)**

---

## Evaluation Metrics

- Runtime per image (ms)
- Average runtime
- Detection rate (%)
- Failure case analysis

---
## Limitations
- Sensitive to illumination changes
- Fails when object color ≈ background
- Requires manual HSV tuning

---
## Academic Context
This project is part of a study:
> “Complexity analysis and experimental evaluation of traditional image processing algorithms for object detection.”

Goal:
- Understand classical methods
- Compare theoretical vs empirical performance
- Analyze strengths and weaknesses