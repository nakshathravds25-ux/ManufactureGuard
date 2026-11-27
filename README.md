# ManufactureGuard — Surface Defect Classification

ManufactureGuard is a group project where we worked on identifying different types of defects on steel surfaces using image processing and machine learning.

We used the NEU Surface Defect Database, which contains images of six types of steel surface defects. The idea was to extract texture features from the images and use ML models to classify the defect type.

## Dataset

We used the NEU Surface Defect Database:

- 1,800 grayscale images
- 6 defect classes
- 300 images per class

The classes are crazing, inclusion, patches, pitted surface, rolled-in scale, and scratches.

Dataset: https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database

## What we worked on

- Extracted texture features from the steel surface images
- Used LBP, GLCM, and Gabor features
- Applied feature selection using ANOVA SelectKBest
- Trained and compared SVM, Random Forest, and Gradient Boosting models
- Evaluated the models using classification metrics and visualizations
- Built a Streamlit app for trying the model on images

## My contribution

I worked on the **feature extraction and machine-learning part** of the project. This included working with texture features from images and using them for model training and classification.

## Workflow

```text
Steel defect images
        ↓
Texture feature extraction
(LBP, GLCM, Gabor)
        ↓
Feature standardization
        ↓
Feature selection
        ↓
Machine-learning models
(SVM, Random Forest, Gradient Boosting)
        ↓
Defect classification and evaluation
```

## Features used

- **LBP (Local Binary Patterns):** used to capture local texture patterns at different scales
- **GLCM:** used to calculate texture properties such as contrast, energy, homogeneity, dissimilarity, and correlation
- **Gabor filters:** used to capture texture patterns in different orientations and frequencies

The extracted features were combined and reduced using SelectKBest before training the models.

## Models

We experimented with:

- SVM with RBF kernel
- Random Forest
- Gradient Boosting

## Evaluation

The training pipeline reports accuracy, precision, recall, F1-score, ROC-AUC, classification reports, and confusion matrices. We also used visualizations to understand the model results.

## Tech Stack

Python · scikit-learn · scikit-image · NumPy · Pandas · Matplotlib · Streamlit

## Run locally

```bash
git clone https://github.com/nakshathravds25-ux/ManufactureGuard.git
cd ManufactureGuard
pip install -r requirements.txt
```

Place the NEU-DET dataset under `./data/`, then run:

```bash
python train.py
streamlit run app.py
```

## Live Demo

https://manufactureguard.streamlit.app/

## What I learned

This project gave me practical experience with image-based data, texture feature extraction, feature selection, and comparing machine-learning models. It was also a chance to work with a dataset outside the biology and healthcare topics I usually work on.

This is an academic project, so it is a demonstration of the approach rather than a production quality-control system.
