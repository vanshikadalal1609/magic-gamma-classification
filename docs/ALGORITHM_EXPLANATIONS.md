# Algorithm Explanations — MAGIC Gamma Telescope

This guide explains the five classifiers used in this project in simple language, then connects each one to the actual implementation.

## 1. K-Nearest Neighbors (KNN)

**Core idea:** Similar data points usually belong to similar classes.

KNN is a distance-based algorithm. When a new telescope event arrives, it:
1. Measures the distance between that event and the training examples.
2. Finds the nearest *k* examples.
3. Counts their class labels.
4. Predicts the majority class among those neighbors.

**In this project:** `KNeighborsClassifier(n_neighbors=5)` uses the five nearest training examples.

**Why scaling matters:** Features such as image size and alpha can have different numeric ranges. Without scaling, a large-range feature could dominate distance calculations. The pipeline standardizes features before KNN.

**Strengths:** Easy to understand; can model nonlinear decision boundaries.

**Limitations:** Prediction can be slow on large datasets; performance depends on k and the distance metric; sensitive to irrelevant features and scaling.

**Viva line:** “KNN classifies an event by looking at the classes of its five closest training examples.”

## 2. Gaussian Naive Bayes

**Core idea:** Use Bayes’ theorem to calculate which class is more likely given the observed features.

Bayes’ theorem:

\[
P(C\mid X)=\frac{P(X\mid C)P(C)}{P(X)}
\]

- (P(C\mid X)): probability of class C after seeing the features.
- (P(X\mid C)): likelihood of observing those features in class C.
- (P(C)): prior probability of class C.

“Naive” means it assumes features are conditionally independent given the class. Gaussian means each feature is modelled with a normal (bell-shaped) distribution within each class.

**In this project:** `GaussianNB()` learns class priors and feature distributions from the training data.

**Strengths:** Fast, simple, and useful as a baseline.

**Limitations:** The independence assumption is often unrealistic; correlated features can reduce performance.

**Viva line:** “Gaussian Naive Bayes uses Bayes’ theorem and assumes each feature follows a Gaussian distribution within each class.”

## 3. Logistic Regression

**Core idea:** Estimate the probability that an event belongs to a class.

For binary classification, it applies the sigmoid function to a weighted sum:

\[
P(y=1\mid X)=\frac{1}{1+e^{-z}},\quad z=w_0+w_1x_1+\cdots+w_nx_n
\]

A probability at or above the decision threshold (usually 0.5) is classified as class 1.

**In this project:** `LogisticRegression(max_iter=2000, class_weight="balanced")` is used. Balanced class weights adjust the penalty for mistakes in classes according to their frequencies.

**Strengths:** Fast, interpretable baseline; outputs probabilities.

**Limitations:** A linear decision boundary may not capture complex relationships unless features are transformed.

**Viva line:** “Logistic Regression is a classification algorithm that predicts class probability using the sigmoid function.”

## 4. Support Vector Machine (SVM) with RBF kernel

**Core idea:** Find a decision boundary that separates classes while keeping the margin between classes as wide as possible.

Support vectors are the training points closest to the boundary. They have a strong influence on the final boundary.

A kernel lets SVM model nonlinear patterns. The Radial Basis Function (RBF) kernel measures similarity using distance:

\[
K(x,x')=\exp(-\gamma\|x-x'\|^2)
\]

**In this project:** `SVC(kernel="rbf", probability=True, class_weight="balanced")` uses the RBF kernel and enables probability estimates for ROC-AUC evaluation.

**Strengths:** Effective in high-dimensional spaces; RBF can capture nonlinear patterns.

**Limitations:** Training can become expensive on large datasets; results depend on parameters C and gamma; scaling is important.

**Viva line:** “RBF-SVM finds a maximum-margin boundary and uses a kernel to handle nonlinear class separation.”

## 5. Artificial Neural Network — Multi-Layer Perceptron (MLP)

**Core idea:** Learn patterns by passing inputs through layers of connected artificial neurons.

A neuron computes a weighted sum plus a bias, then applies an activation function:

\[
a=f(w_1x_1+w_2x_2+\cdots+w_nx_n+b)
\]

During training, the network:
1. Performs a forward pass to produce predictions.
2. Calculates prediction error using a loss function.
3. Uses backpropagation to calculate gradients.
4. Updates weights to reduce the loss.
5. Repeats until a stopping condition is reached.

**In this project:** `MLPClassifier(hidden_layer_sizes=(64,32), early_stopping=True, max_iter=300)` uses two hidden layers with 64 and 32 neurons. Early stopping monitors validation performance and can stop training when it no longer improves.

**Strengths:** Learns complex nonlinear relationships; flexible.

**Limitations:** Needs tuning and scaling; can overfit; less interpretable than simpler models; results can vary with random initialization.

**Viva line:** “The MLP learns nonlinear patterns through hidden layers, forward propagation and backpropagation.”

## Why the same preprocessing pipeline?

Every model is wrapped in a scikit-learn Pipeline:

1. **SimpleImputer(median):** replaces missing numeric values with the median learned from training data.
2. **StandardScaler:** transforms features using training-set means and standard deviations.
3. **Classifier:** fits the selected algorithm.

Because imputation and scaling are inside the pipeline, they are fitted on the training split rather than the test split. This helps prevent data leakage.

## Quick comparison

| Algorithm | Main idea | Key project setting |
|---|---|---|
| KNN | Vote among nearest examples | k = 5 |
| Gaussian Naive Bayes | Bayes’ theorem + Gaussian features | GaussianNB |
| Logistic Regression | Sigmoid probability model | max_iter = 2000 |
| SVM | Maximum-margin boundary + RBF kernel | kernel = rbf |
| MLP | Neural network with hidden layers | 64, 32 neurons |

## Important implementation note

The current benchmark chooses the “best” model using F1-score on the same held-out test split used in the report. This is acceptable as a learning benchmark, but it can make the reported winner optimistic. For a stronger research-quality comparison, use cross-validation on the training data for model selection, then evaluate the chosen pipeline once on a separate untouched test set.
