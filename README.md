# FlowerInsight AI

**Intelligent Flower Classification Using ResNet50, MobileNetV2, and Grad-CAM**

FlowerInsight AI is a web-based image classification project for recognizing flower categories from the **Oxford Flowers 102** dataset. The project is being developed as a Machine Learning Final Exam project.

## Project Overview

| Item | Description |
|---|---|
| Project name | FlowerInsight AI |
| Theme | Nature — Flora and Biodiversity |
| Data type | Image Data |
| Dataset | Oxford Flowers 102 |
| Target classes | 102 flower categories |
| Deep learning models | ResNet50 and MobileNetV2 |
| Explainability | Grad-CAM |
| Planned web framework | Flask |

## Objectives

- Build image classification models for the 102 flower categories.
- Train and evaluate ResNet50 and MobileNetV2 under a consistent experimental setup.
- Compare model performance using relevant classification metrics.
- Provide visual explanations with Grad-CAM.
- Develop a responsive web application for image upload and prediction.

## Dataset

The project uses the Oxford Flowers 102 dataset provided by the Visual Geometry Group (VGG), University of Oxford.

- Official dataset page: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/
- Image archive: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
- Image labels: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
- Official data splits: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat

The dataset contains 102 flower categories and 8,189 images. The repository does not include the image archive; download it from the official source and follow the instructions in [dataset/README.md](dataset/README.md).

## Repository Structure

```text
flowerinsight-ai/
├── app/                  # Flask application (to be implemented)
├── dataset/              # Dataset instructions; raw data is not committed
├── models/               # Trained model artifacts (to be added)
├── notebooks/            # Exploration, preprocessing, and experiments
├── results/              # Evaluation outputs and visualizations
├── docs/                 # Project documentation
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Python 3.10 or newer is recommended.

1. Clone this repository:
   ```bash
   git clone https://github.com/kenirgi-data/flowerinsight-ai.git
   cd flowerinsight-ai
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   ```

   Windows:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download and prepare the dataset using [dataset/README.md](dataset/README.md).

The training notebooks and Flask application will be added as development progresses.

## Models and Evaluation

The planned comparison uses:
- **ResNet50** — a deep convolutional neural network with residual connections.
- **MobileNetV2** — a lightweight convolutional neural network designed for efficient inference.

Both models will be evaluated using the same data split and evaluation procedure. Planned metrics include accuracy, precision, recall, macro F1-score, confusion matrix, and inference time. Actual scores will be reported here after experiments are completed; no performance results are claimed at this initial stage.

## Explainable AI

Grad-CAM is planned to visualize image regions that contribute to a model's prediction. These visualizations will be added after the trained models and application integration are ready.

## Web Application

A Flask-based web application is planned with:
- Image upload and flower prediction.
- Top-3 predicted categories and confidence scores.
- ResNet50 and MobileNetV2 comparison.
- Grad-CAM visualization.
- Prediction history and model evaluation visualizations.

## Results

Training curves, metric tables, confusion matrices, and Grad-CAM examples will be added to the `results/` directory after experiments are run.

## Live Demo

**Not deployed yet.** The public demo URL will be added here after deployment.

## Project Status

<sub>Initial repository setup. Dataset verification, preprocessing, model training, evaluation, Grad-CAM, and Flask deployment are pending.</sub>

## Acknowledgment

Oxford Flowers 102 is provided by the Visual Geometry Group (VGG), University of Oxford. Please consult the official dataset page and its accompanying documentation for dataset details and usage terms.
