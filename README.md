# MAGIC Gamma Telescope Classification

**Author:** Vanshika Dalal  
**Goal:** Classify telescope air-shower events as gamma-ray signal (**g**) or hadron background (**h**) using supervised machine learning.

## Project overview
This project uses the MAGIC Gamma Telescope dataset from the UCI Machine Learning Repository. It demonstrates data loading, preprocessing, model training, evaluation and model export.

### Algorithms compared
1. K-Nearest Neighbors (KNN)
2. Gaussian Naive Bayes
3. Logistic Regression
4. Support Vector Machine (RBF kernel)
5. Artificial Neural Network (MLP)

## Dataset
Download the [MAGIC Gamma Telescope dataset from UCI](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope). Put `magic04.data` in the `data/` folder. The training script also attempts an automatic download if the file is absent.

The dataset has 10 numerical features: `fLength, fWidth, fSize, fConc, fConc1, fAsym, fM3Long, fM3Trans, fAlpha, fDist`. Labels are `g` (gamma) and `h` (hadron).

## Run locally
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python src/train.py
```

Optional: `python src/train.py --data data/magic04.data --test-size 0.2 --seed 42`

## Evaluation

The initial GitHub Actions training run completed successfully. On the stratified 80/20 test split (seed 42), the ANN (MLP) achieved the highest F1-score: **90.64%** (accuracy 87.49%, ROC-AUC 93.21%). See [RESULTS.md](RESULTS.md) for the complete measured comparison and caveats. The raw metrics are in [results/model_comparison.csv](results/model_comparison.csv).

A stratified train/test split is used. Imputation and standardization are fitted inside each model pipeline to avoid preprocessing leakage. Metrics include accuracy, precision, recall, F1-score, ROC-AUC, classification reports and confusion matrices. Gamma (`g`) is the positive class.

Generated in `outputs/`:
- `model_comparison.csv` — metrics for all models
- `confusion_matrix_*.png` — per-model confusion matrices
- `roc_curves.png` — ROC comparison
- `best_model.joblib` — model with the highest test F1-score

No scores are invented or hard-coded; run the project to generate results from the dataset.

## Structure
```
data/                 # Put magic04.data here (not committed)
notebooks/            # Notebook walkthrough
docs/                 # Algorithm guide, viva bank and presentation guide
results/              # Recorded benchmark metrics and comparison chart
outputs/              # Generated plots, metrics and model
src/train.py          # End-to-end ML pipeline
requirements.txt
```

## Presentation-ready resources

The repository includes materials to help explain and present the project:

- [Model comparison chart](results/model_comparison.svg) — visual comparison of accuracy, F1-score and ROC-AUC using the recorded metrics.
- [Algorithm explanations](docs/ALGORITHM_EXPLANATIONS.md) — beginner-friendly explanations of KNN, Gaussian Naive Bayes, Logistic Regression, RBF-SVM and MLP.
- [Viva question bank](docs/VIVA_QUESTION_BANK.md) — 75 concise questions and answers, plus a 60-second project explanation.
- [Presentation guide](docs/PRESENTATION_GUIDE.md) — suggested 8-slide structure, speaking script, and presentation checklist.

## License
This project is distributed under the [MIT License](LICENSE).

## Automated training
GitHub Actions is configured to install dependencies, download the UCI dataset, train all five classifiers, and publish the generated evaluation files as a workflow artifact. See the [Actions tab](../../actions) for run status and downloadable results.

## Note
Educational project; not a production astronomy detection system. Results vary with data, split and software versions.

## Citation
Dua, D. and Graff, C. (2019). UCI Machine Learning Repository: MAGIC Gamma Telescope Data Set. https://doi.org/10.24432/C52C8B
