# Don't Step Into My Zone": Ground-view Adversarial Patches for Privacy-aware Management in COTS Robot Vacuum Cleaner

---

## Table of Contents

- [Installation](#installation)
- [RelatedCode](#RelatedCode)
- [Prerequisites](#Prerequisites)
- [Steps](#Steps)
- [Files](#Files)
- [Acknowledgements](#acknowledgements)

---

## Installation
Follow the installation instructions in the related code to install the corresponding model.

## RelatedCode
One stage object detection models:

yolov5-pytorch: https://github.com/bubbliiiing/yolov5-pytorch

yolov7-pytorch: https://github.com/bubbliiiing/yolov7-pytorch

ssd-pytorch: https://github.com/bubbliiiing/ssd-pytorch/tree/bilibili

retinanet-pytorch: https://github.com/bubbliiiing/retinanet-pytorch/

Two stage object detection models:

Faster_RCNN: https://github.com/Jasonlee1995/Faster_RCNN

easy_detection: https://github.com/misads/easy_detection


### Prerequisites
- Python >= 3.7
- Package Manager (e.g., pip, npm)

### Steps
```bash
# Download this repository
cd specific-repository

# Install dependencies
pip install -r requirements.txt

# The same goes for other models
```

### Files
All 6 models contain (adversarial) training files, e.g., yolov5-pytorch/utils/utils_fit_adv.py,yolov5-pytorch/train.py and perspective transformation algorithm perspective_trans.py.

### Acknowledgements
We would like to express our gratitude to the following github repositories for their support and contributions to this project:

Model codes:
yolov5-pytorch, yolov7-pytorch, ssd-pytorch, retinanet-pytorch, Faster_RCNN, easy_detection

Datasets:
- gbgs Computer Vision Project: https://universe.roboflow.com/tst-ewk7h/gbgs
- robot-cleaner Computer Vision Project: https://universe.roboflow.com/leo-moon-ekhvq/robot-cleaner
