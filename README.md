# Machine Learning Lab

A hands-on learning and portfolio project developed throughout my Bachelor's degree in Artificial Intelligence. The goal is to build an understanding of machine learning through readable code, reproducible experiments, visualizations, and critical evaluation.

## Experiments

| Experiment | Models | Datasets |
| --- | --- | --- |
| [Classical classifier comparison](experiments/classical_ml/classifier_comparison.py) | K-nearest neighbors, decision tree, random forest | Iris, Wine |

The first experiment demonstrates the supervised classification workflow: feature visualization, stratified train/test splitting, standardization fitted on training data only, model training, prediction, accuracy and confusion matrices. The deliberately explicit implementation serves as a study reference before refactoring.

## Getting started

Prerequisites: Python 3.11 or newer (Python 3.12 recommended), Git, and a terminal. The following commands use PowerShell.

```powershell
git clone https://github.com/ziggkaizen/machine-learning-lab.git
Set-Location machine-learning-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
python experiments/classical_ml/classifier_comparison.py
```

The script prints results and opens Matplotlib figures. Set `SHOW_INDIVIDUAL_MATRICES = True` in the script to show the individual confusion matrices as well as the combined comparison.

## Initial results

Observed in the initial experiment using a stratified 75/25 train/test split and `random_state=42` for the split and stochastic classifiers.

| Classifier | Iris (38 test samples) | Wine (45 test samples) |
| --- | ---: | ---: |
| K-nearest neighbors | 92.11% | 93.33% |
| Decision tree | 89.47% | 95.56% |
| Random forest | 92.11% | 100.00% |

All models use the same split within each dataset. Features are standardized using the training set; tree-based models do not normally require scaling. Classifier hyperparameters are defaults apart from the random seeds. The script has not yet implemented cross-validation or hyperparameter tuning.

These are educational single-split results, not a production benchmark. Perfect accuracy on 45 Wine test observations does not establish perfect generalization, and small score differences may reflect the chosen split or software version.

## Roadmap

- [ ] Refactor repeated logic into small reusable functions, with consistent naming and tests.
- [ ] Compare scaled and unscaled KNN; use preprocessing pipelines and stratified cross-validation.
- [ ] Add baselines, hyperparameter tuning, precision, recall, macro F1, and timing measurements.
- [ ] Extend visualizations with normalized confusion matrices, decision trees, and feature importance.
- [ ] Export reproducible experiment results and add automated checks.
- [ ] Add further classical ML, neural network, and deep learning experiments as the course progresses.

## Repository structure

```text
machine-learning-lab/
├── experiments/
│   └── classical_ml/
│       └── classifier_comparison.py
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
└── pyproject.toml
```

Shared modules, tests, and additional experiment categories will be introduced when needed.

## References and attribution

- [scikit-learn: Iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)
- [scikit-learn: Wine dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)
- [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris)
- [UCI Wine dataset](https://archive.ics.uci.edu/dataset/109/wine)
- [Matplotlib documentation](https://matplotlib.org/stable/)

The initial experiment grew out of a university programming exercise. The repository contains an educational implementation, not a copy of the course materials. AI-assisted documentation and code review were used during development.

## License

Project code is released under the [MIT License](LICENSE). Third-party libraries and datasets retain their own licenses and attribution requirements.
