# MAGIC Gamma Telescope — Viva Question Bank

Answers are deliberately short and easy to say aloud. Understand the idea rather than memorising every sentence.

## A. Project introduction

**1. What is the aim of your project?**  
To classify telescope events as gamma-ray signal or hadron background using machine learning.

**2. What is MAGIC?**  
MAGIC stands for Major Atmospheric Gamma Imaging Cherenkov. It is a telescope system used to study high-energy gamma rays.

**3. What is the dataset source?**  
The MAGIC Gamma Telescope dataset from the UCI Machine Learning Repository.

**4. What are the output classes?**  
Gamma (`g`) and hadron (`h`).

**5. Is this supervised or unsupervised learning?**  
Supervised learning, because the dataset already contains class labels.

**6. Is this classification or regression?**  
Binary classification, because the model predicts one of two categories.

**7. What is one row in the dataset?**  
One recorded telescope air-shower event represented by numerical features and a class label.

**8. How many input features are used?**  
Ten numerical features.

**9. Name the features.**  
fLength, fWidth, fSize, fConc, fConc1, fAsym, fM3Long, fM3Trans, fAlpha and fDist.

**10. Why is classification useful here?**  
It helps distinguish likely gamma-ray events from hadron background events.

## B. Machine learning basics

**11. What is a feature?**  
An input variable used by the model to make a prediction.

**12. What is a label?**  
The correct output or target that the model learns to predict.

**13. What is training data?**  
The portion of data used to teach the model.

**14. What is test data?**  
Separate data used to check how the trained model performs on unseen examples.

**15. Why split the dataset?**  
To estimate how well the model works on data it did not train on.

**16. What is overfitting?**  
When a model learns the training data too closely and performs poorly on new data.

**17. What is underfitting?**  
When a model is too simple to learn the important patterns.

**18. What is data leakage?**  
When information from the test set or future data accidentally influences training.

**19. Why use a random seed?**  
To make the train/test split and model randomness reproducible.

**20. Why use stratified splitting?**  
It keeps approximately the same class proportions in both training and test sets.

## C. Preprocessing

**21. Why check missing values?**  
Many algorithms cannot directly handle missing numeric values.

**22. What is imputation?**  
Replacing missing values with a reasonable estimate.

**23. Why use the median?**  
The median is less affected by extreme values than the mean.

**24. What is feature scaling?**  
Putting numerical features on comparable scales.

**25. Why is scaling important for KNN and SVM?**  
Their calculations depend on distances or feature magnitudes.

**26. Does every algorithm need scaling equally?**  
No. Distance-based and gradient-based methods often benefit greatly; tree-based models are usually less sensitive.

**27. What is a Pipeline in scikit-learn?**  
A sequence of preprocessing and modelling steps that are fitted and applied together.

**28. How does a pipeline help prevent leakage?**  
It learns imputation and scaling parameters from the training data when the pipeline is fitted.

## D. Algorithms

**29. Explain KNN in one sentence.**  
It predicts the class by voting among the nearest training examples.

**30. What does k = 5 mean?**  
The five nearest examples vote on the predicted class.

**31. What is Naive Bayes?**  
A probabilistic classifier based on Bayes’ theorem.

**32. Why is it called naive?**  
Because it assumes features are conditionally independent given the class.

**33. What does Gaussian mean in Gaussian Naive Bayes?**  
It models each feature with a normal distribution within each class.

**34. What is Logistic Regression used for?**  
Classification; it estimates the probability of a class using a sigmoid function.

**35. What is the sigmoid function?**  
A function that maps a real-valued input to a value between 0 and 1.

**36. What is SVM?**  
A classifier that finds a decision boundary with a maximum margin between classes.

**37. What are support vectors?**  
Training points closest to the decision boundary.

**38. What is a kernel?**  
A function that lets an SVM model relationships in a transformed feature space.

**39. Why use the RBF kernel?**  
It can model nonlinear decision boundaries.

**40. What is an ANN?**  
A network of connected artificial neurons that learns patterns from data.

**41. What is an MLP?**  
A feed-forward neural network with one or more hidden layers.

**42. What do 64 and 32 mean in hidden_layer_sizes?**  
The network has two hidden layers: the first has 64 neurons and the second has 32.

**43. What is an activation function?**  
A function applied to a neuron's weighted input to help the network learn nonlinear patterns.

**44. What is backpropagation?**  
A method for calculating how each weight contributed to the prediction error.

**45. What is early stopping?**  
Stopping training when validation performance stops improving, helping reduce overfitting.

## E. Evaluation metrics

**46. What is accuracy?**  
The fraction of all predictions that are correct.

**47. What is precision?**  
Of the events predicted as gamma, the fraction that are actually gamma.

**48. What is recall?**  
Of all actual gamma events, the fraction correctly detected.

**49. What is F1-score?**  
The harmonic mean of precision and recall.

**50. Why not use accuracy alone?**  
Accuracy can hide poor performance on one class, especially when classes are imbalanced.

**51. What is a confusion matrix?**  
A table showing correct and incorrect predictions for each class.

**52. What is a false positive in this project?**  
A hadron event incorrectly predicted as gamma.

**53. What is a false negative?**  
A gamma event incorrectly predicted as hadron.

**54. What is ROC-AUC?**  
A measure of how well a model ranks positive examples above negative examples across thresholds.

**55. What does an AUC near 1 mean?**  
Strong separation between the two classes; 0.5 is roughly chance-level ranking.

**56. Which class is treated as positive?**  
Gamma (`g`), encoded as 1.

## F. Results and implementation

**57. Which model achieved the highest F1-score in the recorded run?**  
ANN (MLP), with an F1-score of 90.64%.

**58. What was its accuracy?**  
Approximately 87.49%.

**59. What was its ROC-AUC?**  
Approximately 93.21%.

**60. Why can accuracy be lower than F1-score?**  
They measure different things. F1 balances precision and recall for the positive class; accuracy measures all correct predictions.

**61. Why compare multiple algorithms?**  
Different algorithms learn different patterns, so comparison helps identify a suitable model.

**62. What does joblib do in this project?**  
It saves the trained model so it can be loaded later without retraining.

**63. What is GitHub Actions doing?**  
It automatically installs dependencies, runs the training script and uploads generated results when the workflow is triggered.

**64. What is reproducibility?**  
The ability to repeat an experiment with the same setup and obtain consistent results.

**65. What files does the project generate?**  
A model comparison CSV, confusion-matrix images, an ROC plot and a saved best model.

**66. Why use Python?**  
It has useful data science libraries such as pandas, NumPy, Matplotlib and scikit-learn.

**67. What is pandas used for?**  
Loading, cleaning and organising tabular data.

**68. What is scikit-learn used for?**  
Preprocessing, splitting data, training classifiers and evaluating predictions.

## G. Honest limitations and improvement questions

**69. Is 90.64% guaranteed on every run?**  
No. Results can vary with data splits, random initialization and software versions.

**70. Is the reported score a final production guarantee?**  
No. It is a benchmark from one stratified 80/20 split with seed 42.

**71. What is one limitation of the current evaluation?**  
The model winner is selected using the same test split used for reporting, which can make the estimate optimistic.

**72. How would you improve the evaluation?**  
Use cross-validation on the training data for model selection, then evaluate once on an untouched test set.

**73. What other improvements could be added?**  
Hyperparameter tuning, calibration, feature importance or explainability, a prediction interface, and monitoring for data drift.

**74. Can this project be used as a real telescope control system?**  
No. It is an educational machine-learning project and would need scientific validation and operational testing before any real deployment.

**75. What did you learn from this project?**  
I learned the end-to-end ML workflow: data loading, preprocessing, model comparison, evaluation, saving a model and automating execution.

## 60-second project explanation

“My project is MAGIC Gamma Telescope Classification. The goal is to classify recorded telescope events into gamma-ray signal or hadron background. I used the UCI dataset, which contains ten numerical input features and a labelled output. I cleaned and prepared the data, used a stratified train-test split, and built preprocessing pipelines with median imputation and standardization. I compared KNN, Gaussian Naive Bayes, Logistic Regression, RBF-SVM and an Artificial Neural Network. In the recorded run, the MLP achieved the highest F1-score of 90.64%. I evaluated the models using accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices. I also automated the training process using GitHub Actions. This is an educational benchmark, and my next evaluation improvement would be cross-validation with a separate untouched final test set.”
