# Project Presentation Guide

## Suggested title

**MAGIC Gamma Telescope Event Classification Using Machine Learning**

Subtitle: A comparative study of five supervised learning algorithms  
Presenter: Vanshika Dalal

## Suggested 8-slide structure

### Slide 1 — Title
- Project name
- Your name and course/department
- Technologies: Python, pandas, scikit-learn, Matplotlib, GitHub Actions

**Say:** “This project applies supervised machine learning to distinguish gamma-ray signal events from hadron background events in telescope data.”

### Slide 2 — Problem statement
- Telescope observations contain different types of air-shower events.
- The task is to classify each labelled event as gamma (`g`) or hadron (`h`).
- This is a binary classification problem.

**Say:** “The challenge is to learn patterns from measured event features and predict the correct event category.”

### Slide 3 — Dataset and features
- Source: UCI Machine Learning Repository — MAGIC Gamma Telescope.
- Ten numerical features.
- Target: `g` or `h`.
- Include a simple table listing the feature names.

**Say:** “Each row represents an event. The ten measurements are model inputs, and the class column is the target.”

### Slide 4 — Methodology / workflow
Show this flow:

Dataset → Data validation → Train/test split → Imputation and scaling → Train five classifiers → Evaluate → Save model and plots

Mention:
- Stratified 80/20 split
- Random seed 42
- Median imputation
- StandardScaler
- Preprocessing fitted within each model pipeline

### Slide 5 — Algorithms compared
Use one short line each:
- KNN: nearest-neighbour voting
- Gaussian Naive Bayes: probability using Bayes’ theorem
- Logistic Regression: sigmoid-based class probability
- RBF-SVM: maximum-margin nonlinear classifier
- MLP: neural network with two hidden layers (64, 32)

Do not explain every mathematical detail on this slide; keep the deeper explanation for questions.

### Slide 6 — Results
Use the chart in [Model comparison chart](../results/model_comparison.svg) and the values in [RESULTS.md](../RESULTS.md).

Key recorded result:
- ANN (MLP): F1 90.64%
- ANN (MLP): accuracy 87.49%
- ANN (MLP): ROC-AUC 93.21%

Explain that F1 balances precision and recall. Do not say “90.64% accuracy”; that is the F1-score.

### Slide 7 — Implementation and automation
- Python and scikit-learn pipeline
- Metrics and confusion matrices generated automatically
- Model saved using joblib
- GitHub Actions runs training and uploads result artifacts

**Say:** “The workflow makes the experiment repeatable and keeps the generated results available as a build artifact.”

### Slide 8 — Conclusion, limitations and future work
**Conclusion**
- Compared five supervised classifiers.
- MLP led the recorded benchmark by F1-score.
- Automated the training and reporting workflow.

**Limitations**
- One held-out split is not enough to establish robust generalization.
- The winning model was selected using the same split used for reporting.
- The project is educational, not a validated operational astronomy system.

**Future work**
- Cross-validation and a separate untouched final test set
- Hyperparameter tuning
- Feature explainability and error analysis
- Interactive prediction interface

## 90-second presentation script

“Good morning. My project is MAGIC Gamma Telescope Event Classification using Machine Learning. The objective is to classify telescope air-shower events into gamma-ray signal and hadron background.

I used the MAGIC Gamma Telescope dataset from the UCI Machine Learning Repository. It contains ten numerical features for each event and a class label. I treated gamma as the positive class.

First, I validated the data and created a stratified 80/20 train-test split with a fixed random seed. I used median imputation and standard scaling inside scikit-learn pipelines. Then I compared five algorithms: KNN, Gaussian Naive Bayes, Logistic Regression, RBF-SVM and an Artificial Neural Network.

I evaluated them using accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices. In the recorded benchmark, the MLP achieved the highest F1-score at 90.64%, with an accuracy of 87.49%.

I also added GitHub Actions so the training process can run automatically and upload the generated plots, metrics and model. One limitation is that model selection and reporting use the same held-out split. A stronger next step is cross-validation for model selection and a separate untouched test set. Thank you.”

## Questions to be ready for

1. Why is gamma the positive class?
2. Why did you use F1-score as a comparison metric?
3. What does standardization do?
4. What is the difference between precision and recall?
5. Why did MLP outperform the other models in this run?
6. What is the RBF kernel?
7. What does early stopping do?
8. How do you avoid data leakage?
9. How can you reproduce the result?
10. What would you improve next?

## Presentation hygiene

- Say “F1-score of 90.64%,” not “accuracy of 90.64%.”
- Describe the result as a recorded benchmark on one split.
- Do not claim the model is production-ready or scientifically validated.
- Be able to explain every algorithm at a high level.
- Keep the notebook/code available in case someone asks how the result was generated.
