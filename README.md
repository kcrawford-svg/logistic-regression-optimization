# Logistic Regression Optimization — Custom BFGS, Multi-Class, and SciPy Comparison  

This repository contains a **manual implementation** of Logistic Regression optimized using **BFGS (Broyden–Fletcher–Goldfarb–Shanno)**, along with comparative experiments against **SciPy’s `fmin_bfgs`** implementation.
---

## Project Overview

The goal of this project was to:
- Implement **Binary Logistic Regression** using **Gradient Descent**, **Stochastic Gradient Descent**, and **Quasi-Newton (BFGS)** optimization.
- Extend the model to **Multi-Class classification** via **One-vs-All** training.
- Evaluate and visualize **hyperparameter tuning** effects (learning rate `η`, regularization strength `C`, solver type, etc.).
- Implement **BFGS from scratch** using NumPy (no SciPy dependency) and compare performance to **SciPy’s `fmin_bfgs`**.

---


---

## Key Features

### Enhanced BFGS Logistic Regression
- Implements multiple optimization solvers:
  - **Steepest Descent**
  - **Stochastic Gradient Descent**
  - **BFGS (via SciPy’s `fmin_bfgs`)**
- Supports **L1**, **L2**, and **ElasticNet** regularization.

### Multi-Class Logistic Regression
- Uses **One-vs-All** strategy to train separate binary classifiers for each class.
- Final prediction based on maximum class probability (`argmax`).

### BFGS (Manually implemented)
- Rank-2 Hessian update implemented manually:
  - Uses curvature information via `(yk.T @ s)` denominator.
  - Includes **Armijo backtracking line search** and **positive-definiteness safeguards**.
- Matches theoretical structure of quasi-Newton optimization.
- Compared against **SciPy’s** optimizer for runtime and accuracy.

---

## ⚙️ Installation

```bash
# Clone repository
git clone https://github.com/<your-username>/logreg-bfgs-optimization.git
cd logreg-bfgs-optimization

# Set up environment
conda create -n logreg-bfgs python=3.11
conda activate logreg-bfgs
pip install numpy pandas matplotlib scikit-learn scipy




