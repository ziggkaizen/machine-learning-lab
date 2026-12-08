# Machine Learning Lab

A hands-on learning and portfolio project developed throughout my Bachelor's degree in Artificial Intelligence. The goal is to build an understanding of machine learning through readable code, reproducible experiments, visualizations, and critical evaluation.

## Experiments

| Experiment | Models | Datasets |
| --- | --- | --- |
| [Classical classifier comparison](experiments/classical_ml/classifier_comparison.py) | K-nearest neighbors, decision tree, random forest | Iris, Wine |
| [Iris MLP classifier](experiments/neural_networks/iris_mlp_classifier.py) | Multi-layer perceptron (MLP) | Iris |

The first experiment demonstrates the supervised classification workflow: feature visualization, stratified train/test splitting, standardization fitted on training data only, model training, prediction, accuracy and confusion matrices. The MLP experiment introduces fully connected neural networks, ReLU hidden activations, softmax output, class probabilities and training loss. Both scripts use deliberately explicit implementations as study references before refactoring.

## Getting started

Prerequisites: Python 3.11 or newer (Python 3.12 recommended), Git, and a terminal. The following commands use PowerShell.

```powershell
git clone https://github.com/ziggkaizen/machine-learning-lab.git
Set-Location machine-learning-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
```

Run either experiment from the repository root:

```powershell
python experiments/classical_ml/classifier_comparison.py
python experiments/neural_networks/iris_mlp_classifier.py
```

Both scripts print results and open Matplotlib figures. In the classical classifier script, set `SHOW_INDIVIDUAL_MATRICES = True` to show the individual confusion matrices as well as the combined comparison. The MLP script prints predictions, an example probability vector, training and test accuracy, completed epochs and final training loss, then displays the training loss curve.

## Initial results

### Classical classifier comparison

Observed in the initial experiment using a stratified 75/25 train/test split and `random_state=42` for the split and stochastic classifiers.

| Classifier | Iris (38 test samples) | Wine (45 test samples) |
| --- | ---: | ---: |
| K-nearest neighbors | 92.11% | 93.33% |
| Decision tree | 89.47% | 95.56% |
| Random forest | 92.11% | 100.00% |

All models use the same split within each dataset. Features are standardized using the training set; tree-based models do not normally require scaling. Classifier hyperparameters are defaults apart from the random seeds. The script has not yet implemented cross-validation or hyperparameter tuning.

These are educational single-split results, not a production benchmark. Perfect accuracy on 45 Wine test observations does not establish perfect generalization, and small score differences may reflect the chosen split or software version.

### Iris MLP classifier

The current script trains a fully connected 4 → 8 → 3 network with 67 trainable parameters (56 weights and 11 biases), ReLU in the hidden layer, softmax in the output layer and the default Adam optimizer. StandardScaler is fitted on the training set only.

The following results were observed during the initial learning experiment, using the same non-stratified 75/25 Iris split (112 training samples and 38 test samples), with `random_state=42` for both the split and the classifier.

| Hidden neurons | Max epochs | Completed epochs | Training accuracy | Test accuracy | Final training loss | Convergence warning |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 1000 | 1000 | 84.82% | 84.21% | 0.5589 | Yes |
| 2 | 5000 | 2777 | 96.43% | 97.37% | 0.2877 | No |
| 8 | 5000 | 1312 | 96.43% | 100.00% | 0.0961 | No |

The current script implements the last configuration; the other rows record earlier manual runs, not an automated comparison. Extending training improved the two-neuron model on this split. Increasing the hidden layer size reduced the observed training loss and the number of epochs required to satisfy the stopping criterion. Fewer epochs do not necessarily mean shorter training time, and satisfying the stopping criterion does not establish that the optimal parameters were found.

The MLP retains its original non-stratified split to preserve these results, so its accuracy is not directly comparable with the classical classifiers' stratified Iris results. The same test split was inspected across configurations; it is no longer a blind final evaluation set. Correctly classifying all 38 test samples does not establish perfect generalization. Training loss is not validation loss. Future comparisons should use shared stratified splits, training-only cross-validation and a held-out final evaluation protocol.

## Roadmap

- [ ] Refactor repeated logic into small reusable functions, with consistent naming and tests.
- [ ] Compare scaled and unscaled KNN; use preprocessing pipelines and stratified cross-validation.
- [ ] Add baselines, hyperparameter tuning, precision, recall, macro F1, and timing measurements.
- [ ] Extend visualizations with normalized confusion matrices, decision trees, and feature importance.
- [ ] Export reproducible experiment results and add automated checks.
- [ ] Automate MLP architecture and training-budget comparisons across multiple seeds; plot loss curves together and add confusion matrices.
- [ ] Inspect learned MLP weights and biases and verify a manual forward pass against the fitted classifier.
- [ ] Establish a shared evaluation protocol for classical classifiers and MLP; use pipelines and training-only model selection.
- [ ] Add further classical ML, neural network, and deep learning experiments as the course progresses.

## Repository structure

```text
machine-learning-lab/
├── experiments/
│   ├── classical_ml/
│   │   └── classifier_comparison.py
│   └── neural_networks/
│       └── iris_mlp_classifier.py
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
- [scikit-learn: MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [scikit-learn: StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Matplotlib documentation](https://matplotlib.org/stable/)

The initial experiment grew out of a university programming exercise. The repository contains an educational implementation, not a copy of the course materials. AI-assisted documentation and code review were used during development.

## License

Project code is released under the [MIT License](LICENSE). Third-party libraries and datasets retain their own licenses and attribution requirements.
