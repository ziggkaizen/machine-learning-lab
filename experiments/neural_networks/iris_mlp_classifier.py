"""Neural Network Lab — Iris classification with an MLP.

Purpose
-------
This script is a learning reference for the supervised neural network workflow:
load labelled data, split and standardize features, define an architecture,
train an MLP, predict unseen labels, and evaluate its performance and loss.

The experiment uses one fully connected hidden layer with eight ReLU neurons.
The explicit, sequential structure is intentional: each step can be studied
independently before refactoring. The original non-stratified train/test split
is retained to reproduce the results from the initial learning experiment.

Run with Python after installing scikit-learn and matplotlib. The script prints
predictions, example class probabilities, accuracy and training statistics,
then displays the training loss curve.

Post-exam roadmap — future GitHub portfolio project (machine-learning-lab)
-------------------------------------------------------------------------
The following are planned improvements, not features already implemented.

1. Code quality and structure
   - Refactor data preparation, model training, evaluation and visualization
     into small reusable functions; add a main() function and entry-point guard.
   - Use a loop to compare hidden_layer_sizes=(1,), (2,), (3,) and (8,).
     Train a fresh classifier for each configuration and collect its results.

2. Experiment design and reproducibility
   - Establish a stratified split shared across the Iris experiments.
   - Wrap StandardScaler and MLPClassifier in a scikit-learn Pipeline so
     preprocessing is fitted independently inside each cross-validation fold.
   - Compare architectures, training budgets and multiple initialization seeds
     using stratified cross-validation on training data. Report mean scores
     and variability; reserve a held-out test set for final evaluation.
   - Record epochs, convergence warnings, parameter counts and training times.
     Investigate whether additional capacity improves generalization rather
     than assuming that lower training loss or a larger network is better.

3. Visualization and interpretation
   - Plot training loss curves for multiple architectures on shared axes.
   - Add confusion matrices, precision, recall and macro F1; inspect errors.
   - Inspect learned weights, biases and class probabilities; implement a small
     manual forward pass and verify it against the fitted classifier.
   - Compare the MLP with the classical classifiers using identical splits
     and evaluation protocols. Save selected figures and experiment results.

4. Testing and portfolio documentation
   - Add lightweight tests for preprocessing, prediction and evaluation.
   - Update the repository README with run instructions, observed results,
     limitations, dataset attribution and selected figures.
   - Keep the existing dependency configuration and introduce shared modules
     only when reuse justifies them.

Interpretation: these are educational single-split results, not a production
benchmark. A perfect score on 38 test samples does not establish perfect
real-world generalization. Because this split has already been inspected
while comparing configurations, it is not a fresh, blind final test set.
"""

import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


### DATASET AND PREPROCESSING ################################################

# 1. Load the Iris dataset: 150 samples, four numeric features and three species.
# X is the feature matrix (samples x features); y contains the class IDs.
data = load_iris()
X = data.data
y = data.target

# 2. Split the data before fitting the scaler or classifier.
# The default test_size is 25%. random_state fixes the randomized split.
# Keep the original non-stratified split to preserve the baseline results.
# Use stratify=y in future experiments and establish a new baseline.
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

# 3. Standardize features to bring their scales into a comparable range.
# StandardScaler subtracts each training feature's mean and divides by its
# standard deviation (using a scale of 1 for constant features).
# fit_transform() learns and applies the training statistics; transform()
# reuses them on test data. Never fit the scaler on the test set or scale y.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


### MODEL ARCHITECTURE AND TRAINING ##########################################

# 4. Define a fully connected 4 -> 8 -> 3 network with 67 trainable parameters:
# 4 * 8 + 8 * 3 = 56 weights and 8 + 3 = 11 biases.
# The input nodes represent features and have no bias of their own.
# hidden_layer_sizes=(8,) is a one-element tuple specifying one hidden layer.
# ReLU is applied in the hidden layer; scikit-learn uses softmax in the output
# layer for this multiclass classification task.
model = MLPClassifier(
    hidden_layer_sizes=(8,),
    activation="relu",
    max_iter=5000,
    random_state=42,
)

# The default optimizer is Adam. With this stochastic optimizer, max_iter
# limits the number of epochs (full passes over the training data).
# Training can stop sooner when the loss improvement satisfies the stopping
# criterion. A fixed random_state helps reproduce randomized training under
# the same software/environment settings; it does not guarantee accuracy.
# 5. Learn weights and biases from the scaled training features and labels.
model.fit(X_train_scaled, y_train)


### PREDICTION AND EVALUATION ################################################

# 6. Generate class predictions and estimated probabilities on unseen features.
# predict() returns a class ID per sample; predict_proba() returns a probability
# vector per sample, with columns ordered according to model.classes_.
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)

# 7. Evaluate predictions against the true labels, not against y_pred itself.
# score() returns classification accuracy as a fraction between 0 and 1.
# Comparing training and test accuracy can reveal signs of poor generalization.
train_accuracy = model.score(X_train_scaled, y_train)
test_accuracy = model.score(X_test_scaled, y_test)

# n_iter_ records the number of completed epochs for Adam. loss_ stores the
# final training objective (cross-entropy loss including L2 regularization).
# loss_curve_ contains one recorded training loss per epoch. Lower training
# loss does not necessarily imply higher accuracy or better generalization.
print("=== IRIS MLP CLASSIFIER ===")
print(f"Architecture:       {model.hidden_layer_sizes}")
print(f"Predicted:          {y_pred}")
print(f"Actual:             {y_test}")
print(f"Probability classes: {model.classes_}")
print(f"First sample probabilities: {y_proba[0]}")
print(f"Training accuracy:  {train_accuracy:.2%}")
print(f"Test accuracy:      {test_accuracy:.2%}")
print(f"Training epochs:    {model.n_iter_}")
print(f"Final training loss: {model.loss_:.6f}")


### TRAINING LOSS VISUALIZATION ##############################################

# 8. Plot the recorded training objective against the epoch number.
# Explicit x-values start at epoch 1 rather than the default list index 0.
# This is training loss, not validation or test loss; the curve alone cannot
# establish how well the model generalizes to unseen samples.
plt.figure()
plt.plot(range(1, len(model.loss_curve_) + 1), model.loss_curve_)
plt.title("Training loss for MLPClassifier")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
