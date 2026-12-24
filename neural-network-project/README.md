Neural Network Classification and Numerical Optimization

Author: Wendy Wang    
Development Environment:MATLAB R2026a  
Date:December 2026

Project Overview

This project explores the application of neural networks and numerical optimization to handwritten digit classification. A feedforward neural network was implemented in MATLAB to classify handwritten digits from 5 to 9.

Mathematical Methods

- Feedforward Neural Networks
- Forward Propagation and Backpropagation
- Gradient Descent
- Softmax and Cross-Entropy Loss
- Numerical Gradient Checking
- Validation-Based Model Selection

Network Architecture

| Layer | Size |
|---|---:|
| Input Layer | 64 |
| Hidden Layer | 16 |
| Output Layer | 5 |
| Total Trainable Parameters | 1,125 |

Dataset

| Dataset | Number of Samples |
|---|---:|
| Training Set | 1,500 |
| Validation Set | 402 |
| Test Set | 896 |

Experimental Results

| Model | Test Errors | Test Accuracy |
|---|---:|---:|
| Least-Squares Classification | 51 | 94.31% |
| Neural Network | 38 | 95.76% |

The neural network reduced the number of test classification errors by approximately 25.49% compared with the least-squares model.

Numerical gradient checking passed with a maximum difference of 3.578 × 10⁻¹⁰.

Project Files

- `run_project2.m` — MATLAB implementation
- `report.pdf` — Mathematical derivations, methodology, and experimental analysis
- `figures/` — Handwritten digit samples and training loss curves

Technical Skills

MATLAB, Machine Learning, Neural Networks, Numerical Optimization, Linear Algebra, Mathematical Modeling, and Data Analysis.

Acknowledgments

This project was completed as part of MATH 3710 at the University of Connecticut.