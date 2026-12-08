"""Classical Machine Learning Lab — Iris and Wine classification.

Purpose
-------
This script is a learning reference for the classical machine learning workflow:
load labelled datasets, visualize features, split data, standardize features,
train classifiers, predict unseen labels, and evaluate the results.

The experiment compares K-Nearest Neighbors (KNN), Decision Tree and Random
Forest on the same stratified train/test split within each dataset. It uses
scikit-learn's default classifier hyperparameters except for random_state.
The explicit, repetitive structure is intentional at this stage: each step
is visible and can be studied independently before refactoring.

Run with Python after installing scikit-learn and matplotlib. The script prints
predictions, accuracy and confusion matrices, then displays the figures.
Set SHOW_INDIVIDUAL_MATRICES to True to also display individual matrices.

Post-exam roadmap — future GitHub portfolio project (machine-learning-lab)
-----------------------------------------------------------------------
The following are planned improvements, not features already implemented.

1. Code quality and structure
   - Refactor repeated dataset and classifier logic into reusable functions.
   - Use dictionaries and loops to handle multiple datasets and models.
   - Adopt consistent PEP 8 naming, type hints where useful, and a main()
     function with an if __name__ == "__main__" guard.
   - Keep the custom accuracy examples as learning material; use one metric
     implementation in the actual experiment.

2. Experiment design and reproducibility
   - Compare KNN with and without feature scaling; use unscaled features for
     tree-based models, which normally do not require standardization.
   - Use a scikit-learn Pipeline for KNN preprocessing and classification so
     scaling is fitted independently inside each cross-validation fold.
   - Add stratified cross-validation and report mean scores and variability.
   - Tune selected hyperparameters with GridSearchCV on training data only,
     keeping a held-out test set for final evaluation after model selection.
   - Include a simple baseline (e.g. DummyClassifier), training and prediction
     times, and comparisons of training versus validation scores.
   - Add precision, recall and macro F1 alongside accuracy; investigate errors
     rather than relying on a single metric.

3. Visualization and interpretation
   - Add accuracy comparison plots and normalized confusion matrices with
     comparable color scales. Use a consistent accessible class palette.
   - Plot small decision trees and investigate feature importance, noting that
     impurity-based feature importance has limitations.
   - Explore more feature pairs or dimensionality reduction for visualization;
     distinguish a 2D projection from the features actually used by a model.
   - Save selected figures and experiment results for reproducible reports.

4. Testing and portfolio documentation
   - Add tests for custom accuracy functions and the experiment workflow.
   - Create a README with the project's purpose, dataset sources, setup/run
     instructions, results, screenshots, limitations and lessons learned.
   - Add a dependency file with tested versions, a .gitignore and an appropriate
     license; document dataset and source-code attribution where required.
   - Keep generated files, virtual environments and local configuration out
     of version control unless they are deliberately published artifacts.
   - Add lightweight automated tests in GitHub Actions once the code is modular.
   - Expand to new datasets or classifiers only when a clear experiment calls
     for them; avoid building an unnecessary framework or GUI.

Interpretation: a high score on a small test split is not proof of perfect
real-world generalization. This experiment is educational, not a production
benchmark. Report what was actually evaluated and avoid overstating results.
"""

import matplotlib.pyplot as plt

from sklearn.datasets import load_wine, load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import metrics


# False: show the two scatter plots and one combined confusion-matrix figure.
# True: also create the six individual confusion-matrix figures for inspection.
SHOW_INDIVIDUAL_MATRICES = False


def calculate_accuracy(y_actual, y_predicted):
    """Return the fraction of correct predictions for aligned NumPy arrays.

    Inputs must be non-empty, one-dimensional arrays of equal length.
    The result is a fraction between 0 and 1, not a percentage.
    """
    # Element-wise comparison produces a Boolean array, one value per sample.
    # NumPy treats True as 1 and False as 0 when calculating the mean.
    return (y_actual == y_predicted).mean()


def calculate_accuracy_2(y_actual, y_predicted):
    """Demonstrate the same accuracy calculation using an explicit loop."""
    correct = y_actual == y_predicted
    accurate = 0

    # Count correct predictions and divide by the total number of samples.
    for is_correct in correct:
        if is_correct:
            accurate += 1

    return accurate / len(y_actual)


def calculate_accuracy_3(y_actual, y_predicted):
    """Demonstrate accuracy using Python's built-in sum function."""
    correct = y_actual == y_predicted
    # True contributes 1 to the sum; False contributes 0.
    return sum(correct) / len(y_actual)


### IRIS DATASET ##############################################################

# 1. Load the Iris dataset.
# load_iris() returns a Bunch: a dictionary-like object containing the data,
# class labels and metadata such as feature_names and target_names.
iris_data = load_iris()

# X conventionally denotes the feature matrix: rows = samples, columns = features.
# y denotes the target vector: one numeric class label per sample.
# Iris contains 150 samples, four numeric features and three flower species.
IRIS_X = iris_data.data
iris_y = iris_data.target

# 2. Visualize two features, not the complete four-dimensional feature space.
# In X[:, -2:], ':' selects all rows and '-2:' selects the last two columns.
# The original feature matrix is retained for training all models.
IRIS_X_2d = IRIS_X[:, -2:]

# Start a new figure so later scatter plots do not overlap this one.
plt.figure()

# This exploratory plot shows the full dataset; when using plots to make
# modeling decisions, inspect training data only to preserve a blind test set.
# One marker represents one sample. Its coordinates are the two raw feature
# values; c=iris_y maps the numeric class labels to colors using Set1.
# alpha controls transparency, and s controls marker area in points squared.
iris_scatter = plt.scatter(
    IRIS_X_2d[:, 0],
    IRIS_X_2d[:, 1],
    c=iris_y,
    cmap="Set1",
    alpha=0.8,
    s=35
)

plt.title("Iris Dataset - Feature Distribution")
# Read axis labels from dataset metadata instead of hardcoding feature names.
plt.xlabel(iris_data.feature_names[-2])
plt.ylabel(iris_data.feature_names[-1])

# legend_elements() returns (handles, labels). Use the generated marker handles
# and replace the numeric labels with the dataset's human-readable class names.
# The class IDs here are consecutive integers matching the target_names order.
# Convert target_names to a Python list for compatibility with plt.legend().
# loc="best" attempts to position the legend where it obscures the least data.
plt.legend(
    handles=iris_scatter.legend_elements()[0],
    labels=iris_data.target_names.tolist(),
    title="Species",
    loc="best"
)

# Adjust spacing to reduce clipping and overlap of labels and titles.
plt.tight_layout()

# 3. Initialize three classifier objects with default hyperparameters.
# KNN is a lazy learner: fit() retains the training examples (and may build a
# search index). Prediction uses the nearest neighbors; the default is k=5
# with uniform voting weights and Euclidean distance (Minkowski p=2).
iris_KNN_model = KNeighborsClassifier()

# A decision tree is an eager learner: fit() learns feature/threshold splits
# that separate classes. Prediction follows the learned tree to a leaf.
iris_DT_model = DecisionTreeClassifier(random_state=42)

# A random forest is an ensemble of decision trees. Bootstrap sampling and
# random feature selection at splits create diversity between trees. During
# classification, scikit-learn averages the trees' class probabilities and
# selects the most probable class (often explained as voting).
# Fixing random_state makes randomized training reproducible under the same
# software/environment settings; it does not improve accuracy by itself.
iris_RF_model = RandomForestClassifier(random_state=42)

# 4. Make a single train/test split shared by all three Iris classifiers.
# Default test_size is 25% here: the test set is held out from model fitting.
# random_state fixes the randomized split, while stratify approximately
# preserves the original class proportions in both subsets.
IRIS_X_train, IRIS_X_test, iris_y_train, iris_y_test = train_test_split(
    IRIS_X,
    iris_y,
    random_state=42,
    stratify=iris_y
)

# Standardize each feature using statistics from the training set only.
# StandardScaler normally subtracts the feature mean and divides by its standard
# deviation. This makes differently scaled features more comparable for KNN.
iris_scaler = StandardScaler()

# fit_transform() learns the training means and scales, then transforms X_train.
# transform() applies those SAME parameters to X_test without learning from it.
# Fitting on the entire dataset would leak test information into training.
# Fitting separately on the test set would change the learned coordinate system.
# Target labels y are class IDs and must not be standardized.
IRIS_X_train_scaled = iris_scaler.fit_transform(IRIS_X_train)
IRIS_X_test_scaled = iris_scaler.transform(IRIS_X_test)

# 5. Train each model using features and their corresponding correct labels.
# All three currently receive scaled features, preserving the original design.
# Trees normally do not need scaling; use unscaled inputs for them in a later
# refactor. If changing preprocessing, keep it consistent between fit/predict.
iris_KNN_model.fit(IRIS_X_train_scaled, iris_y_train)
iris_DT_model.fit(IRIS_X_train_scaled, iris_y_train)
iris_RF_model.fit(IRIS_X_train_scaled, iris_y_train)

# 6. Predict labels for the held-out feature vectors, without passing y_test.
# Use each fitted classifier's own predict() method; mixing up the model
# references would silently invalidate the comparison.
iris_KNN_y_pred = iris_KNN_model.predict(IRIS_X_test_scaled)
iris_DT_y_pred = iris_DT_model.predict(IRIS_X_test_scaled)
iris_RF_y_pred = iris_RF_model.predict(IRIS_X_test_scaled)

# A confusion matrix has actual classes as rows and predicted classes as columns.
# The main diagonal counts correct predictions; off-diagonal cells count errors.
# For these splits every class is present, so the default sorted class order
# matches target_names. For arbitrary data, pass explicit labels if necessary.
cm_iris_knn = metrics.confusion_matrix(iris_y_test, iris_KNN_y_pred)
cm_iris_dt = metrics.confusion_matrix(iris_y_test, iris_DT_y_pred)
cm_iris_rf = metrics.confusion_matrix(iris_y_test, iris_RF_y_pred)

# Accuracy = number of correct predictions / number of test samples.
# This is equivalent to metrics.accuracy_score() for these inputs.
iris_knn_accuracy = calculate_accuracy(y_actual=iris_y_test, y_predicted=iris_KNN_y_pred)
iris_dt_accuracy = calculate_accuracy(y_actual=iris_y_test, y_predicted=iris_DT_y_pred)
iris_rf_accuracy = calculate_accuracy(y_actual=iris_y_test, y_predicted=iris_RF_y_pred)


### WINE DATASET ##############################################################

# 1. Load the Wine dataset: 178 samples, 13 numerical features, three classes.
# The targets identify wine classes, not species or continuous quality ratings.
wine_data = load_wine()

WINE_X = wine_data.data
wine_y = wine_data.target

# Select the final two features for display (OD280/OD315 and proline).
# All 13 features are still available to each classifier during training.
WINE_X_2d = WINE_X[:, -2:]

# 2. Draw a separate scatter plot in the original feature units.
# The very different feature ranges help explain why distance-based models
# such as KNN benefit from feature scaling. The plot itself is not scaled.
plt.figure()

wine_scatter = plt.scatter(
    WINE_X_2d[:, 0],
    WINE_X_2d[:, 1],
    c=wine_y,
    cmap="Set1",
    alpha=0.8,
    s=35
)

plt.title("Wine Dataset - Feature Distribution")
plt.xlabel(wine_data.feature_names[-2])
plt.ylabel(wine_data.feature_names[-1])

plt.legend(
    handles=wine_scatter.legend_elements()[0],
    labels=wine_data.target_names.tolist(),
    title="Wine Class",
    loc="best"
)

plt.tight_layout()

# 3. Create fresh model instances for this dataset. These classifiers learn
# only from Wine; they do not reuse the fitted state of the Iris classifiers.
wine_KNN_model = KNeighborsClassifier()
wine_DT_model = DecisionTreeClassifier(random_state=42)
wine_RF_model = RandomForestClassifier(random_state=42)

# 4. Share the same stratified Wine train/test split across all three models.
WINE_X_train, WINE_X_test, wine_y_train, wine_y_test = train_test_split(
    WINE_X,
    wine_y,
    random_state=42,
    stratify=wine_y
)

# Wine needs its own scaler because its feature definitions and statistics
# differ from Iris. Never reuse a scaler fitted on a different dataset.
wine_scaler = StandardScaler()

WINE_X_train_scaled = wine_scaler.fit_transform(WINE_X_train)
WINE_X_test_scaled = wine_scaler.transform(WINE_X_test)

# 5. Learn from the Wine training set. As for Iris, all three models currently
# receive scaled features for consistency with the original experiment.
wine_KNN_model.fit(WINE_X_train_scaled, wine_y_train)
wine_DT_model.fit(WINE_X_train_scaled, wine_y_train)
wine_RF_model.fit(WINE_X_train_scaled, wine_y_train)

# 6. Generate predictions for the same held-out Wine samples.
wine_KNN_y_pred = wine_KNN_model.predict(WINE_X_test_scaled)
wine_DT_y_pred = wine_DT_model.predict(WINE_X_test_scaled)
wine_RF_y_pred = wine_RF_model.predict(WINE_X_test_scaled)

# Compare predicted labels against the actual test labels only after prediction.
cm_wine_knn = metrics.confusion_matrix(wine_y_test, wine_KNN_y_pred)
cm_wine_dt = metrics.confusion_matrix(wine_y_test, wine_DT_y_pred)
cm_wine_rf = metrics.confusion_matrix(wine_y_test, wine_RF_y_pred)

wine_knn_accuracy = calculate_accuracy(y_actual=wine_y_test, y_predicted=wine_KNN_y_pred)
wine_dt_accuracy = calculate_accuracy(y_actual=wine_y_test, y_predicted=wine_DT_y_pred)
wine_rf_accuracy = calculate_accuracy(y_actual=wine_y_test, y_predicted=wine_RF_y_pred)


### CONSOLE RESULTS ##########################################################

# The format specifier :.2% multiplies a fraction by 100 for display and adds
# the percent sign with two decimal places; it does not change the stored value.
# Predicted and actual arrays have matching order because predict() preserves
# the order of input samples. Use this to inspect individual classification errors.
# A high test score is evidence about this split, not proof of perfect generalization.

print("=== IRIS DATASET ===" + "=" * 80 + "\n")

print("## IRIS KNN")
print("")
print(f"Predicted: {iris_KNN_y_pred}")
print(f"Actual:    {iris_y_test}")
print(f"\nAccuracy:  {iris_knn_accuracy:.2%}")
print("")
print("Confusion matrix:")
print(f"{cm_iris_knn}\n")
print("-" * 70)

print("## IRIS DECISION TREE")
print("")
print(f"Predicted: {iris_DT_y_pred}")
print(f"Actual:    {iris_y_test}")
print(f"\nAccuracy:  {iris_dt_accuracy:.2%}")
print("")
print("Confusion matrix:")
print(f"{cm_iris_dt}\n")
print("-" * 70)

print("## IRIS RANDOM FOREST")
print("")
print(f"Predicted: {iris_RF_y_pred}")
print(f"Actual:    {iris_y_test}")
print(f"\nAccuracy:  {iris_rf_accuracy:.2%}")
print("")
print("Confusion matrix:")
print(f"{cm_iris_rf}\n")
print("-" * 70)

print("\n=== WINE DATASET ===" + "=" * 80 + "\n")

print("## WINE KNN")
print("")
print(f"Predicted: {wine_KNN_y_pred}")
print(f"Actual:    {wine_y_test}")
print(f"\nAccuracy:  {wine_knn_accuracy:.2%}")
print("")
print("Confusion matrix:")
print(f"{cm_wine_knn}\n")
print("-" * 70)

print("## WINE DECISION TREE")
print("")
print(f"Predicted: {wine_DT_y_pred}")
print(f"Actual:    {wine_y_test}")
print(f"\nAccuracy:  {wine_dt_accuracy:.2%}")
print("")
print("Confusion matrix:")
print(f"{cm_wine_dt}\n")
print("-" * 70)

print("## WINE RANDOM FOREST")
print("")
print(f"Predicted: {wine_RF_y_pred}")
print(f"Actual:    {wine_y_test}")
print(f"\nAccuracy:  {wine_rf_accuracy:.2%}")
print("")
print("Confusion matrix:")
print(f"{cm_wine_rf}\n")
print("-" * 70)


### INDIVIDUAL CONFUSION MATRICES (OPTIONAL) ###################################

# ConfusionMatrixDisplay turns the numeric matrix into a labeled heatmap.
# display_labels supplies readable class names in the same order as the matrix.
# Calling plot() without an ax argument creates a separate figure.
# These are optional because the combined figure below shows the same data.
if SHOW_INDIVIDUAL_MATRICES:
    metrics.ConfusionMatrixDisplay(
        confusion_matrix=cm_iris_knn,
        display_labels=iris_data.target_names
    ).plot()
    plt.title(f"Iris - KNN | Accuracy: {iris_knn_accuracy:.2%}")

    metrics.ConfusionMatrixDisplay(
        confusion_matrix=cm_iris_dt,
        display_labels=iris_data.target_names
    ).plot()
    plt.title(f"Iris - DT | Accuracy: {iris_dt_accuracy:.2%}")

    metrics.ConfusionMatrixDisplay(
        confusion_matrix=cm_iris_rf,
        display_labels=iris_data.target_names
    ).plot()
    plt.title(f"Iris - RF | Accuracy: {iris_rf_accuracy:.2%}")

    metrics.ConfusionMatrixDisplay(
        confusion_matrix=cm_wine_knn,
        display_labels=wine_data.target_names
    ).plot()
    plt.title(f"Wine - KNN | Accuracy: {wine_knn_accuracy:.2%}")

    metrics.ConfusionMatrixDisplay(
        confusion_matrix=cm_wine_dt,
        display_labels=wine_data.target_names
    ).plot()
    plt.title(f"Wine - DT | Accuracy: {wine_dt_accuracy:.2%}")

    metrics.ConfusionMatrixDisplay(
        confusion_matrix=cm_wine_rf,
        display_labels=wine_data.target_names
    ).plot()
    plt.title(f"Wine - RF | Accuracy: {wine_rf_accuracy:.2%}")


### COMBINED CLASSIFIER PERFORMANCE COMPARISON ###############################

# A Figure is the whole canvas; each Axes is an individual plotting area.
# subplots(2, 3) returns a Figure and a 2D array of six Axes objects.
# Rows identify datasets (0 = Iris, 1 = Wine); columns identify classifiers
# (0 = KNN, 1 = Decision Tree, 2 = Random Forest).
# figsize specifies the width and height of the entire figure in inches.
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Classifier Performance Comparison")

# Pass an existing Axes to plot() to draw in a specific subplot rather than
# opening another figure. Hide individual colorbars to reduce visual clutter.
# Use a shared color range within each dataset row so equal counts have equal
# colors there. Iris and Wine have different test-set/class sizes; a normalized
# matrix would be more appropriate for comparing per-class rates across datasets.
iris_max_count = max(cm_iris_knn.max(), cm_iris_dt.max(), cm_iris_rf.max())
wine_max_count = max(cm_wine_knn.max(), cm_wine_dt.max(), cm_wine_rf.max())

metrics.ConfusionMatrixDisplay(
    confusion_matrix=cm_iris_knn,
    display_labels=iris_data.target_names
).plot(ax=axes[0, 0], colorbar=False, cmap="Blues",
       im_kw={"vmin": 0, "vmax": iris_max_count})
axes[0, 0].set_title(f"Iris - KNN | {iris_knn_accuracy:.2%}")

metrics.ConfusionMatrixDisplay(
    confusion_matrix=cm_iris_dt,
    display_labels=iris_data.target_names
).plot(ax=axes[0, 1], colorbar=False, cmap="Blues",
       im_kw={"vmin": 0, "vmax": iris_max_count})
axes[0, 1].set_title(f"Iris - DT | {iris_dt_accuracy:.2%}")

metrics.ConfusionMatrixDisplay(
    confusion_matrix=cm_iris_rf,
    display_labels=iris_data.target_names
).plot(ax=axes[0, 2], colorbar=False, cmap="Blues",
       im_kw={"vmin": 0, "vmax": iris_max_count})
axes[0, 2].set_title(f"Iris - RF | {iris_rf_accuracy:.2%}")

metrics.ConfusionMatrixDisplay(
    confusion_matrix=cm_wine_knn,
    display_labels=wine_data.target_names
).plot(ax=axes[1, 0], colorbar=False, cmap="Blues",
       im_kw={"vmin": 0, "vmax": wine_max_count})
axes[1, 0].set_title(f"Wine - KNN | {wine_knn_accuracy:.2%}")

metrics.ConfusionMatrixDisplay(
    confusion_matrix=cm_wine_dt,
    display_labels=wine_data.target_names
).plot(ax=axes[1, 1], colorbar=False, cmap="Blues",
       im_kw={"vmin": 0, "vmax": wine_max_count})
axes[1, 1].set_title(f"Wine - DT | {wine_dt_accuracy:.2%}")

metrics.ConfusionMatrixDisplay(
    confusion_matrix=cm_wine_rf,
    display_labels=wine_data.target_names
).plot(ax=axes[1, 2], colorbar=False, cmap="Blues",
       im_kw={"vmin": 0, "vmax": wine_max_count})
axes[1, 2].set_title(f"Wine - RF | {wine_rf_accuracy:.2%}")

# Adjust spacing, then show all open figures in one call. In a normal desktop
# session, show() can block until the figure windows are closed, so keep it last.
fig.tight_layout()
plt.show()
