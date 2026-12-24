Handwritten Digit Classification Using Numerical Linear Algebra

Author: Wendy Wang  
Development Environment:MATLAB  
Date:November 2026

Project Overview

This project explores mathematical modeling and machine learning techniques for handwritten digit classification. Multiple numerical linear algebra and statistical learning methods were implemented and evaluated in MATLAB to classify handwritten digits from 5 to 9.

Mathematical Methods

- Least-Squares Classification
- Ridge Regression
- Singular Value Decomposition (SVD)
- Principal Component Analysis (PCA)
- Dimensionality Reduction
- K-Means Clustering
- Validation-Based Model Selection

Dataset

| Dataset | Number of Samples |
|---|---:|
| Training Set | 1,500 |
| Validation Set | 402 |
| Test Set | 896 |
| Number of Classes | 5 |

Experimental Results

| Classification Method | Test Errors | Test Accuracy |
|---|---:|---:|
| Baseline Classification | 714 | 20.31% |
| Least-Squares Classification | 51 | 94.31% |
| Ridge Regression | 52 | 94.20% |
| PCA (2 Components) | 373 | 58.37% |
| PCA (10 Components) | 56 | 93.75% |
| PCA (40 Components) | 50 | 94.42% |

Key Findings

- Least-squares classification significantly outperformed the majority-class baseline.
- Ridge regression was evaluated using validation-based hyperparameter selection, with a selected regularization parameter of 0.01.
- PCA with 40 principal components retained approximately 98.97% of the centered data variance and achieved a test accuracy of 94.42%.
- K-means clustering was implemented to investigate the underlying structure of handwritten digit data through unsupervised learning.

Project Files

- `run_project1.m` — MATLAB implementation
- `report.pdf` — Mathematical derivations, methodology, and experimental analysis
- `figures/` — Experimental visualizations

Technical Skills

MATLAB, Numerical Linear Algebra, Machine Learning, Statistical Modeling, Regression Analysis, Dimensionality Reduction, Unsupervised Learning, and Mathematical Modeling.

Acknowledgments

This project was completed as part of MATH 3710 at the University of Connecticut.