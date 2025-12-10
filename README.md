# Breast Cancer Diagnosis Using Ensemble Learning
CST600 — Week 7 Assignment  
**Bagging & Boosting for Stable Clinical Prediction**

---

## 1. Project Overview

This project applies ensemble learning methods—**Bagging** and **Boosting**—to improve the reliability and diagnostic performance of a breast cancer classification system.

A baseline **Decision Tree** model often shows high variance and inconsistent predictions. Ensemble methods help improve stability, reduce false negatives, and provide more trustworthy diagnostic support.

Models compared:

- **Decision Tree Classifier**  
- **BaggingClassifier (50 estimators)**  
- **GradientBoostingClassifier**

Metrics include accuracy, precision, recall, F1 score, confusion matrices, and 5-fold cross-validation.

---

## 2. Dataset

Dataset used: **Breast Cancer Wisconsin Diagnostic Dataset**

Provided by:

sklearn.datasets.load_breast_cancer()


- 569 samples  
- 30 numerical features  
- Labels: *malignant* or *benign*  
- Fully anonymized  

---

## 3. Environment Setup

### Clone the repository


git clone <your-repo-url>
cd <cst600-week07-ensembles-kollam>


### Create and activate virtual environment


python -m venv .venv


Windows:


.venv\Scripts\activate


macOS / Linux:


source .venv/bin/activate


### Install packages


pip install -r requirements.txt


---

## 4. How to Run

Run the project using:



python src/main.py --random-state 42 --outdir figures


This generates:

- Metrics in the console  
- Confusion matrices in `figures/`  
- Cross-validation scores  
- Full comparison of all models  

---

## 5. Project Structure



cst600-week07-ensembles-kollam/
│
├── README.md
├── requirements.txt
│
├── src/
│ ├── data_load.py
│ ├── preprocess.py
│ ├── base_tree.py
│ ├── bagging.py
│ ├── boosting.py
│ ├── evaluate.py
│ └── main.py
│
└── figures/ # generated automatically


---

## 6. Evaluation Metrics Calculated

- Accuracy  
- Precision  
- Recall  
- F1 Score  
- Confusion Matrix (saved as PNG)  
- 5-Fold Stratified Cross-Validation (F1 Score Mean + Std)  

---

## 7. Results Summary

### Decision Tree (Baseline)
- Accuracy: **0.9123**
- Precision: **0.9559**
- Recall: **0.9028**
- F1 Score: **0.9286**
- CV F1: **0.9319 ± 0.0144**

### Bagging (50 Trees)
- Accuracy: **0.9386**
- Precision: **0.9452**
- Recall: **0.9583**
- F1 Score: **0.9517**
- CV F1: **0.9611 ± 0.0164**

### Boosting (GradientBoosting)
- Accuracy: **0.9386**
- Precision: **0.9452**
- Recall: **0.9583**
- F1 Score: **0.9517**
- CV F1: **0.9666 ± 0.0103**

---

## 8. Clinical Interpretation

- Bagging and Boosting provide better diagnostic reliability than the baseline Decision Tree.
- Boosting is the **most stable** model due to the lowest cross-validation variance.
- Higher recall in ensemble models means fewer **false negatives**, essential for detecting malignancies.
- Ensemble models reduce variance and support more robust clinical decision-making.

---

## 9. Responsible Modeling & Guardrails

- Dataset contains **no PHI** (public UCI dataset).  
- Preprocessing is fit only on training data (no leakage).  
- Random seeds ensure reproducibility.  
- Only numerical medical imaging features—no sensitive demographic attributes included.  
- Ensemble methods chosen for stability and interpretability.

---

## 10. Requirements

numpy
pandas
scikit-learn
matplotlib

---