# Model Evaluation Results

**Execution:** GitHub Actions run #1, Python 3.11  
**Dataset:** UCI MAGIC Gamma Telescope  
**Split:** stratified 80% train / 20% test  
**Random seed:** 42  
**Positive class:** gamma (`g`)

## Test-set comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| ANN (MLP) | 87.49% | 87.98% | 93.47% | **90.64%** | 93.21% |
| SVM (RBF) | 86.86% | **89.35%** | 90.51% | 89.93% | 92.23% |
| KNN | 83.62% | 82.92% | **94.12%** | 88.17% | 87.95% |
| Logistic Regression | 77.94% | 84.02% | 81.47% | 82.73% | 83.36% |
| Gaussian Naive Bayes | 72.98% | 73.39% | 91.48% | 81.44% | 74.88% |

**Best model by test F1-score: ANN (MLP), 90.64%.**

These are the measured results from the committed training pipeline, not illustrative or estimated scores. The model was selected using the same held-out test set used for reporting, so treat this as a project benchmark rather than an unbiased final generalization estimate. For a stronger scientific comparison, use cross-validation for model selection and reserve a final untouched test set.

The full confusion matrices, ROC plot, and serialized best model are available in the [GitHub Actions artifact](https://github.com/vanshikadalal1609/magic-gamma-classification/actions/runs/48593214396).
