# FLAVIA Plant Leaf Classification using CNN

## Overview

This project implements a Convolutional Neural Network (CNN) for classification of plant leaf images using the FLAVIA leaf dataset.

The workflow includes:

* Dataset preparation
* Train/validation/test splitting
* Image preprocessing and augmentation
* CNN model construction
* Model training
* Best model selection
* Model evaluation
* Classification report generation
* Confusion matrix visualization

## Dataset

The FLAVIA dataset can be downloaded from:

* [FLAVIA Dataset](http://flavia.sourceforge.net/)
* [FLAVIA Leaf Image Dataset on SourceForge](https://sourceforge.net/projects/flavia/files/Leaf%20Image%20Dataset/1.0/Leaves.tar.bz2/download)

The dataset contains images belonging to **32 plant species**.

The images are divided into:

* **70%** — Training
* **15%** — Validation
* **15%** — Testing

### Dataset Directory Structure

After preparing the dataset, the expected directory structure is:

```text
dataset/
├── train/
│   ├── class_1/
│   ├── class_2/
│   └── ...
├── validation/
│   ├── class_1/
│   ├── class_2/
│   └── ...
└── test/
    ├── class_1/
    ├── class_2/
    └── ...
```

The dataset images are not included in this repository.

## Model

The CNN uses convolutional layers followed by batch normalization and max-pooling layers. Fully connected layers are used for final classification.

The input images are resized to:

```text
256 × 256 × 3
```

Training images are augmented using:

* Shearing
* Horizontal flipping
* Vertical flipping
* Brightness variation
* Rotation
* Zoom

Validation and test images are only rescaled.

## Training

The model was trained using:

| Parameter               | Value                    |
| ----------------------- | ------------------------ |
| Optimizer               | Adam                     |
| Loss function           | Categorical Crossentropy |
| Batch size              | 32                       |
| Maximum epochs          | 40                       |
| Learning-rate scheduler | ReduceLROnPlateau        |
| Model selection         | Best validation accuracy |

The best model weights are selected based on validation accuracy.

## Evaluation

The trained model is evaluated on the test dataset using:

* Test accuracy
* Test loss
* Precision
* Recall
* F1-score
* Confusion matrix

Training and validation accuracy are also visualized to assess model performance.

## Files

```text
Flavia-dataset-classification/
│
├── leaf.py
├── labels.csv
├── README.md
├── requirements.txt
└── .gitignore
```

### `leaf.py`

Contains the complete Python implementation for:

* Dataset preparation
* Train/validation/test splitting
* Image preprocessing
* Data augmentation
* CNN model construction
* Model training
* Best model selection
* Test evaluation
* Classification report
* Confusion matrix

### `labels.csv`

Contains the plant leaf metadata and class information used during dataset preparation.

### `requirements.txt`

Contains the Python packages required to run the project.


## Results

Test performance obtained from the trained CNN:

```text
Test Accuracy: 0.85
Test Loss: 0.46
```

## Author

**Ankitha Shanbhag**
