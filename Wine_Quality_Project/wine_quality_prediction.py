# ================================================================
# WINE QUALITY PREDICTION SYSTEM
# END-TO-END MACHINE LEARNING PROJECT
# ================================================================

# ================================================================
# TASK 1: IMPORT LIBRARIES
# ================================================================

import os
import warnings
import joblib

import pandas as pd
import numpy as np

# IMPORTANT:
# Use a non-interactive backend so graphs don't stop the program.
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# ================================================================
# CREATE OUTPUT FOLDERS
# ================================================================

os.makedirs("plots", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)


# ================================================================
# LOAD DATASET
# ================================================================

print("\n" + "=" * 80)
print("WINE QUALITY PREDICTION SYSTEM")
print("=" * 80)

print("\nLoading dataset...")

df = pd.read_csv("WineQT.csv")

print("Dataset loaded successfully!")


# ================================================================
# TASK 1: LOAD AND UNDERSTAND DATASET
# ================================================================

print("\n" + "=" * 80)
print("TASK 1: LOAD AND UNDERSTAND DATASET")
print("=" * 80)

print("\nFirst 5 records:")
print(df.head().to_string())

print("\nLast 5 records:")
print(df.tail().to_string())

print("\nRandom 5 records:")
print(df.sample(5, random_state=42).to_string())

print("\nDataset Shape:")
print("Rows    :", df.shape[0])
print("Columns :", df.shape[1])

print("\nColumn Names:")
for column in df.columns:
    print("-", column)

print("\nTarget Variable:")
print("quality")

print("\nFeature Description:")

feature_description = {
    "fixed acidity":
        "Fixed acidity level of the wine",

    "volatile acidity":
        "Volatile acidity level",

    "citric acid":
        "Citric acid content",

    "residual sugar":
        "Remaining sugar after fermentation",

    "chlorides":
        "Chloride concentration",

    "free sulfur dioxide":
        "Free sulfur dioxide level",

    "total sulfur dioxide":
        "Total sulfur dioxide level",

    "density":
        "Density of wine",

    "pH":
        "Acidity level of wine",

    "sulphates":
        "Sulphate concentration",

    "alcohol":
        "Alcohol percentage",

    "quality":
        "Wine quality score - TARGET",

    "Id":
        "Unique identifier"
}

for feature, description in feature_description.items():
    print(f"{feature:25} : {description}")


# ================================================================
# TASK 2: BASIC DATA INSPECTION
# ================================================================

print("\n" + "=" * 80)
print("TASK 2: BASIC DATA INSPECTION")
print("=" * 80)

print("\n1. Shape:")
print(df.shape)

print("\n2. Column Names:")
print(df.columns.tolist())

print("\n3. Data Types:")
print(df.dtypes)

print("\n4. Number of Unique Values:")
print(df.nunique())

print("\n5. Quality Distribution:")
quality_distribution = df["quality"].value_counts().sort_index()
print(quality_distribution)

print("\n6. Summary Statistics:")
print(df.describe().to_string())

print("\n7. Missing Values:")
missing_values = df.isnull().sum()
print(missing_values)

print("\nTotal Missing Values:",
      missing_values.sum())

print("\n8. Duplicate Records:")
duplicate_count = df.duplicated().sum()
print("Duplicate rows:", duplicate_count)


# ================================================================
# TASK 3: DATA CLEANING
# ================================================================

print("\n" + "=" * 80)
print("TASK 3: DATA CLEANING")
print("=" * 80)

data = df.copy()

# ------------------------------------------------
# Remove Id
# ------------------------------------------------

if "Id" in data.columns:
    data.drop("Id", axis=1, inplace=True)
    print("\nId column removed successfully.")

# ------------------------------------------------
# Convert columns to numeric
# ------------------------------------------------

for column in data.columns:
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

# ------------------------------------------------
# Missing values
# ------------------------------------------------

missing_after_conversion = data.isnull().sum().sum()

print("\nMissing values after numeric conversion:",
      missing_after_conversion)

if missing_after_conversion > 0:

    print("Missing values found.")

    # Since the dataset is small, remove invalid rows.
    data.dropna(inplace=True)

    print("Rows containing invalid/missing values removed.")

else:

    print("No missing values found.")

# ------------------------------------------------
# Duplicate records
# ------------------------------------------------

duplicates = data.duplicated().sum()

print("\nDuplicate rows:", duplicates)

if duplicates > 0:

    data.drop_duplicates(inplace=True)

    print("Duplicate records removed.")

else:

    print("No duplicate records found.")

# ------------------------------------------------
# Check numerical data
# ------------------------------------------------

print("\nFinal data types:")
print(data.dtypes)

print("\nFinal cleaned dataset shape:")
print(data.shape)

print("\nCleaning completed successfully.")


# ================================================================
# TASK 4: EXPLORATORY DATA ANALYSIS
# ================================================================

print("\n" + "=" * 80)
print("TASK 4: EXPLORATORY DATA ANALYSIS")
print("=" * 80)

quality_counts = data["quality"].value_counts().sort_index()

print("\nWine Quality Distribution:")
print(quality_counts)

most_common_quality = quality_counts.idxmax()
least_common_quality = quality_counts.idxmin()

print("\nMost common quality:")
print(
    most_common_quality,
    "with",
    quality_counts.max(),
    "samples"
)

print("\nLeast common quality:")
print(
    least_common_quality,
    "with",
    quality_counts.min(),
    "samples"
)


# ------------------------------------------------
# Graph 1: Quality Distribution
# ------------------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="quality"
)

plt.title("Wine Quality Distribution")
plt.xlabel("Wine Quality")
plt.ylabel("Number of Wines")

plt.tight_layout()

plt.savefig(
    "plots/01_quality_distribution.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Graph 2: Numerical Features Distribution
# ------------------------------------------------

data.hist(
    figsize=(15, 12),
    bins=20
)

plt.suptitle(
    "Distribution of Numerical Features"
)

plt.tight_layout()

plt.savefig(
    "plots/02_numerical_distributions.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Graph 3: Alcohol vs Quality
# ------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="quality",
    y="alcohol"
)

plt.title("Alcohol vs Wine Quality")
plt.xlabel("Wine Quality")
plt.ylabel("Alcohol")

plt.tight_layout()

plt.savefig(
    "plots/03_alcohol_vs_quality.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Graph 4: Volatile Acidity vs Quality
# ------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="quality",
    y="volatile acidity"
)

plt.title("Volatile Acidity vs Wine Quality")
plt.xlabel("Wine Quality")
plt.ylabel("Volatile Acidity")

plt.tight_layout()

plt.savefig(
    "plots/04_volatile_acidity_vs_quality.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Graph 5: Sulphates vs Quality
# ------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="quality",
    y="sulphates"
)

plt.title("Sulphates vs Wine Quality")
plt.xlabel("Wine Quality")
plt.ylabel("Sulphates")

plt.tight_layout()

plt.savefig(
    "plots/05_sulphates_vs_quality.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Graph 6: pH vs Quality
# ------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="quality",
    y="pH"
)

plt.title("pH vs Wine Quality")
plt.xlabel("Wine Quality")
plt.ylabel("pH")

plt.tight_layout()

plt.savefig(
    "plots/06_ph_vs_quality.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Graph 7: Citric Acid vs Quality
# ------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="quality",
    y="citric acid"
)

plt.title("Citric Acid vs Wine Quality")
plt.xlabel("Wine Quality")
plt.ylabel("Citric Acid")

plt.tight_layout()

plt.savefig(
    "plots/07_citric_acid_vs_quality.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Outlier Detection
# ------------------------------------------------

numeric_features = data.drop(
    "quality",
    axis=1
).columns

plt.figure(figsize=(16, 9))

data[numeric_features].boxplot()

plt.title("Outlier Detection")

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    "plots/08_outlier_detection.png",
    dpi=300
)

plt.close()

print("\nEDA completed.")

print("\nImportant EDA observation:")
print(
    "Higher quality wines generally show higher alcohol levels, "
    "while the quality classes are not evenly distributed."
)


# ================================================================
# TASK 5: CORRELATION ANALYSIS
# ================================================================

print("\n" + "=" * 80)
print("TASK 5: CORRELATION ANALYSIS")
print("=" * 80)

correlation_matrix = data.corr()

print("\nCorrelation with Wine Quality:")

quality_correlation = (
    correlation_matrix["quality"]
    .drop("quality")
    .sort_values(
        ascending=False
    )
)

print(
    quality_correlation.to_string()
)


# ------------------------------------------------
# Correlation Heatmap
# ------------------------------------------------

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Matrix")

plt.tight_layout()

plt.savefig(
    "plots/09_correlation_matrix.png",
    dpi=300
)

plt.close()


print("\nStrong relationships with quality:")

for feature, correlation in quality_correlation.items():

    if abs(correlation) >= 0.50:

        print(
            f"{feature}: {correlation:.3f}"
        )

print("""
Correlation alone should not be used to select features.

Correlation mainly describes pairwise linear relationships.
Machine Learning models can also learn nonlinear relationships
and interactions between multiple features.
""")


# ================================================================
# TASK 6: FEATURE AND TARGET SEPARATION
# ================================================================

print("\n" + "=" * 80)
print("TASK 6: FEATURE AND TARGET SEPARATION")
print("=" * 80)

X = data.drop(
    "quality",
    axis=1
)

y = data["quality"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print("quality")

print("\nX shape:", X.shape)
print("y shape:", y.shape)

print("\nIs Id present in X?")
print("Id" in X.columns)

print("""
The quality column cannot be included in X because quality is the
value that the model is trying to predict.

Including it would cause data leakage.
""")


# ================================================================
# TASK 7: TRAIN-TEST SPLIT
# ================================================================

print("\n" + "=" * 80)
print("TASK 7: TRAIN-TEST SPLIT")
print("=" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:")
print(X_train.shape)

print("\nTesting data:")
print(X_test.shape)

print("\nTraining quality distribution:")
print(
    y_train.value_counts().sort_index()
)

print("\nTesting quality distribution:")
print(
    y_test.value_counts().sort_index()
)

print("""
Stratification keeps the quality-class distribution approximately
consistent between training and testing data.

The model must be evaluated on unseen testing data because evaluating
only on training data can hide overfitting.
""")


# ================================================================
# TASK 8: FEATURE SCALING
# ================================================================

print("\n" + "=" * 80)
print("TASK 8: FEATURE SCALING")
print("=" * 80)

print("""
StandardScaler is used for:
- Logistic Regression
- Support Vector Machine
- K-Nearest Neighbors

These algorithms can be affected by differences in feature scales.

Random Forest is generally less sensitive to feature scaling because
it uses decision trees and threshold-based splits.
""")


# ================================================================
# TASK 9: MODEL TRAINING
# ================================================================

print("\n" + "=" * 80)
print("TASK 9: MODEL TRAINING")
print("=" * 80)


# ------------------------------------------------
# Logistic Regression
# ------------------------------------------------

print("\nTraining Logistic Regression...")

logistic_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    )
])

logistic_model.fit(
    X_train,
    y_train
)

logistic_pred = logistic_model.predict(
    X_test
)

print("Logistic Regression completed.")


# ------------------------------------------------
# Random Forest
# ------------------------------------------------

print("\nTraining Random Forest...")

random_forest_model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(
    X_train,
    y_train
)

random_forest_pred = random_forest_model.predict(
    X_test
)

print("Random Forest completed.")


# ------------------------------------------------
# SVM
# ------------------------------------------------

print("\nTraining Support Vector Machine...")

svm_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        SVC(
            probability=True,
            random_state=42
        )
    )
])

svm_model.fit(
    X_train,
    y_train
)

svm_pred = svm_model.predict(
    X_test
)

print("SVM completed.")


# ------------------------------------------------
# KNN
# ------------------------------------------------

print("\nTraining K-Nearest Neighbors...")

knn_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        KNeighborsClassifier(
            n_neighbors=5
        )
    )
])

knn_model.fit(
    X_train,
    y_train
)

knn_pred = knn_model.predict(
    X_test
)

print("KNN completed.")

print("\nAll four required models have been trained.")


# ================================================================
# TASK 10: MODEL EVALUATION
# ================================================================

print("\n" + "=" * 80)
print("TASK 10: MODEL EVALUATION")
print("=" * 80)


def evaluate_model(
    model_name,
    y_true,
    y_pred
):

    return {
        "Model": model_name,

        "Accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "Precision": precision_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    }


results = []

results.append(
    evaluate_model(
        "Logistic Regression",
        y_test,
        logistic_pred
    )
)

results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        random_forest_pred
    )
)

results.append(
    evaluate_model(
        "SVM",
        y_test,
        svm_pred
    )
)

results.append(
    evaluate_model(
        "KNN",
        y_test,
        knn_pred
    )
)


results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(
    results_df.round(4).to_string(
        index=False
    )
)


# Save results
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)


# ------------------------------------------------
# Best and Worst Model
# ------------------------------------------------

best_index = results_df[
    "F1 Score"
].idxmax()

worst_index = results_df[
    "F1 Score"
].idxmin()

best_model_name = results_df.loc[
    best_index,
    "Model"
]

worst_model_name = results_df.loc[
    worst_index,
    "Model"
]

print(
    "\nBest original model:",
    best_model_name
)

print(
    "Worst original model:",
    worst_model_name
)


# ------------------------------------------------
# Model comparison graph
# ------------------------------------------------

results_plot = results_df.set_index(
    "Model"
)[
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
]

results_plot.plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Machine Learning Model Comparison")

plt.ylabel("Score")

plt.ylim(
    0,
    1
)

plt.xticks(
    rotation=20
)

plt.tight_layout()

plt.savefig(
    "plots/10_model_comparison.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Classification Reports
# ------------------------------------------------

predictions = {
    "Logistic Regression": logistic_pred,
    "Random Forest": random_forest_pred,
    "SVM": svm_pred,
    "KNN": knn_pred
}

for model_name, prediction in predictions.items():

    print("\n" + "-" * 70)

    print(
        model_name,
        "Classification Report"
    )

    print("-" * 70)

    print(
        classification_report(
            y_test,
            prediction,
            zero_division=0
        )
    )


# ================================================================
# TASK 11: CONFUSION MATRIX
# ================================================================

print("\n" + "=" * 80)
print("TASK 11: CONFUSION MATRIX ANALYSIS")
print("=" * 80)


best_prediction = predictions[
    best_model_name
]

quality_labels = sorted(
    y.unique()
)

cm = confusion_matrix(
    y_test,
    best_prediction,
    labels=quality_labels
)

print("\nConfusion Matrix:")
print(cm)


plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=quality_labels,
    yticklabels=quality_labels
)

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.xlabel(
    "Predicted Quality"
)

plt.ylabel(
    "Actual Quality"
)

plt.tight_layout()

plt.savefig(
    "plots/11_confusion_matrix.png",
    dpi=300
)

plt.close()


# ------------------------------------------------
# Most confused pair
# ------------------------------------------------

cm_without_diagonal = cm.copy()

np.fill_diagonal(
    cm_without_diagonal,
    0
)

max_confusion = np.unravel_index(
    np.argmax(cm_without_diagonal),
    cm_without_diagonal.shape
)

actual_confused_quality = quality_labels[
    max_confusion[0]
]

predicted_confused_quality = quality_labels[
    max_confusion[1]
]

confusion_count = cm_without_diagonal[
    max_confusion
]

print("\nMost frequently confused pair:")

print(
    f"Actual quality {actual_confused_quality} "
    f"was predicted as {predicted_confused_quality} "
    f"{confusion_count} times."
)

print("""
Neighboring quality scores can be difficult to distinguish because
their chemical properties may overlap.

For example, quality 5 and quality 6 wines may have very similar
chemical characteristics.
""")


# ================================================================
# TASK 12: FEATURE IMPORTANCE
# ================================================================

print("\n" + "=" * 80)
print("TASK 12: FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)


feature_importance = pd.DataFrame({
    "Feature": X.columns,

    "Importance":
        random_forest_model.feature_importances_
})

feature_importance.sort_values(
    by="Importance",
    ascending=False,
    inplace=True
)

print("\nFeature Importance Ranking:")

print(
    feature_importance.to_string(
        index=False
    )
)


# ------------------------------------------------
# Most important feature
# ------------------------------------------------

most_important_feature = (
    feature_importance.iloc[0]["Feature"]
)

print(
    "\nMost important feature:",
    most_important_feature
)


# ------------------------------------------------
# Feature importance graph
# ------------------------------------------------

plt.figure(figsize=(10, 7))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title(
    "Random Forest Feature Importance"
)

plt.tight_layout()

plt.savefig(
    "plots/12_feature_importance.png",
    dpi=300
)

plt.close()


# Save feature importance
feature_importance.to_csv(
    "results/feature_importance.csv",
    index=False
)

print("""
A feature with low correlation can still be useful because a Machine
Learning model can learn nonlinear relationships and interactions.
""")


# ================================================================
# TASK 13: MODEL IMPROVEMENT
# ================================================================

print("\n" + "=" * 80)
print("TASK 13: MODEL IMPROVEMENT")
print("=" * 80)

print(
    "\nImproving the best original model:",
    best_model_name
)


# ------------------------------------------------
# Improvement strategy
# ------------------------------------------------

if best_model_name == "Random Forest":

    improved_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

elif best_model_name == "Logistic Regression":

    improved_model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LogisticRegression(
                C=0.5,
                max_iter=3000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

elif best_model_name == "SVM":

    improved_model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            SVC(
                C=2,
                kernel="rbf",
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

else:

    improved_model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            KNeighborsClassifier(
                n_neighbors=7,
                weights="distance"
            )
        )
    ])


improved_model.fit(
    X_train,
    y_train
)

improved_prediction = improved_model.predict(
    X_test
)


original_best_f1 = f1_score(
    y_test,
    best_prediction,
    average="weighted"
)

improved_f1 = f1_score(
    y_test,
    improved_prediction,
    average="weighted"
)

original_best_accuracy = accuracy_score(
    y_test,
    best_prediction
)

improved_accuracy = accuracy_score(
    y_test,
    improved_prediction
)

print("\nOriginal model accuracy:",
      round(original_best_accuracy, 4))

print("Improved model accuracy:",
      round(improved_accuracy, 4))

print("\nOriginal model F1:",
      round(original_best_f1, 4))

print("Improved model F1:",
      round(improved_f1, 4))


if improved_f1 > original_best_f1:

    print(
        "\nResult: Performance improved."
    )

elif improved_f1 < original_best_f1:

    print(
        "\nResult: Original model performed better."
    )

else:

    print(
        "\nResult: Performance remained approximately the same."
    )


# ================================================================
# TASK 14: HYPERPARAMETER TUNING
# ================================================================

print("\n" + "=" * 80)
print("TASK 14: HYPERPARAMETER TUNING")
print("=" * 80)

print(
    "\nStarting GridSearchCV for:",
    best_model_name
)

# ------------------------------------------------
# Parameter grid
# ------------------------------------------------

if best_model_name == "Random Forest":

    tuning_model = RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    param_grid = {
        "n_estimators": [200, 400],

        "max_depth": [
            None,
            10,
            15
        ],

        "min_samples_split": [
            2,
            4
        ],

        "max_features": [
            "sqrt",
            "log2"
        ]
    }


elif best_model_name == "Logistic Regression":

    tuning_model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LogisticRegression(
                max_iter=3000,
                random_state=42
            )
        )
    ])

    param_grid = {
        "model__C": [
            0.1,
            1,
            10
        ],

        "model__class_weight": [
            None,
            "balanced"
        ]
    }


elif best_model_name == "SVM":

    tuning_model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            SVC(
                probability=True,
                random_state=42
            )
        )
    ])

    param_grid = {
        "model__C": [
            0.5,
            1,
            2
        ],

        "model__kernel": [
            "rbf",
            "linear"
        ],

        "model__class_weight": [
            None,
            "balanced"
        ]
    }


else:

    tuning_model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            KNeighborsClassifier()
        )
    ])

    param_grid = {
        "model__n_neighbors": [
            3,
            5,
            7,
            9
        ],

        "model__weights": [
            "uniform",
            "distance"
        ],

        "model__p": [
            1,
            2
        ]
    }


# ------------------------------------------------
# Grid Search
# ------------------------------------------------

grid_search = GridSearchCV(
    estimator=tuning_model,

    param_grid=param_grid,

    cv=5,

    scoring="f1_weighted",

    n_jobs=-1,

    verbose=1
)

grid_search.fit(
    X_train,
    y_train
)


# ------------------------------------------------
# Best parameters
# ------------------------------------------------

print("\nBest Parameters:")

print(
    grid_search.best_params_
)


print("\nBest Cross-Validation F1 Score:")

print(
    round(
        grid_search.best_score_,
        4
    )
)


# ------------------------------------------------
# Tuned model
# ------------------------------------------------

tuned_model = grid_search.best_estimator_

tuned_prediction = tuned_model.predict(
    X_test
)


# ------------------------------------------------
# Tuned model metrics
# ------------------------------------------------

tuned_accuracy = accuracy_score(
    y_test,
    tuned_prediction
)

tuned_precision = precision_score(
    y_test,
    tuned_prediction,
    average="weighted",
    zero_division=0
)

tuned_recall = recall_score(
    y_test,
    tuned_prediction,
    average="weighted",
    zero_division=0
)

tuned_f1 = f1_score(
    y_test,
    tuned_prediction,
    average="weighted",
    zero_division=0
)


print("\nTUNED MODEL TEST RESULTS")

print(
    "Accuracy :",
    round(tuned_accuracy, 4)
)

print(
    "Precision:",
    round(tuned_precision, 4)
)

print(
    "Recall   :",
    round(tuned_recall, 4)
)

print(
    "F1 Score :",
    round(tuned_f1, 4)
)


# ================================================================
# FINAL MODEL COMPARISON
# ================================================================

print("\n" + "=" * 80)
print("FINAL MODEL COMPARISON")
print("=" * 80)


tuned_result = pd.DataFrame([{
    "Model":
        "Tuned " + best_model_name,

    "Accuracy":
        tuned_accuracy,

    "Precision":
        tuned_precision,

    "Recall":
        tuned_recall,

    "F1 Score":
        tuned_f1
}])


final_comparison = pd.concat(
    [
        results_df,
        tuned_result
    ],
    ignore_index=True
)

print(
    final_comparison.round(4).to_string(
        index=False
    )
)


final_comparison.to_csv(
    "results/final_model_comparison.csv",
    index=False
)


# ------------------------------------------------
# Select final model
# ------------------------------------------------

final_index = final_comparison[
    "F1 Score"
].idxmax()

final_model_name = final_comparison.loc[
    final_index,
    "Model"
]


if final_model_name == (
    "Tuned " + best_model_name
):

    final_model = tuned_model

    final_prediction = tuned_prediction

else:

    model_dictionary = {
        "Logistic Regression":
            logistic_model,

        "Random Forest":
            random_forest_model,

        "SVM":
            svm_model,

        "KNN":
            knn_model
    }

    final_model = model_dictionary[
        final_model_name
    ]

    final_prediction = predictions[
        final_model_name
    ]


print(
    "\nFINAL SELECTED MODEL:",
    final_model_name
)


# ================================================================
# TASK 15: BUILD WINE QUALITY PREDICTION SYSTEM
# ================================================================

print("\n" + "=" * 80)
print("TASK 15: WINE QUALITY PREDICTION SYSTEM")
print("=" * 80)


def get_quality_category(
    quality
):

    if quality in [3, 4]:

        return "Poor"

    elif quality == 5:

        return "Average"

    elif quality == 6:

        return "Good"

    elif quality in [7, 8]:

        return "Excellent"

    else:

        return "Unknown"


def predict_wine_quality(
    fixed_acidity,
    volatile_acidity,
    citric_acid,
    residual_sugar,
    chlorides,
    free_sulfur_dioxide,
    total_sulfur_dioxide,
    density,
    pH,
    sulphates,
    alcohol
):

    input_data = pd.DataFrame(
        [[
            fixed_acidity,
            volatile_acidity,
            citric_acid,
            residual_sugar,
            chlorides,
            free_sulfur_dioxide,
            total_sulfur_dioxide,
            density,
            pH,
            sulphates,
            alcohol
        ]],
        columns=X.columns
    )

    # Prediction
    prediction = final_model.predict(
        input_data
    )[0]

    # Probability
    if hasattr(
        final_model,
        "predict_proba"
    ):

        probabilities = (
            final_model
            .predict_proba(input_data)[0]
        )

        confidence = (
            np.max(probabilities) * 100
        )

    else:

        confidence = None

    category = get_quality_category(
        prediction
    )

    return (
        prediction,
        category,
        confidence
    )


# ================================================================
# TASK 16: QUALITY INTERPRETATION
# ================================================================

print("\n" + "=" * 80)
print("TASK 16: QUALITY INTERPRETATION")
print("=" * 80)

print("""
Quality Interpretation:

3 - 4  -> Poor
5      -> Average
6      -> Good
7 - 8  -> Excellent
""")


# ================================================================
# EXAMPLE PREDICTION
# ================================================================

print("\nExample Wine Prediction:")

example_prediction = predict_wine_quality(
    fixed_acidity=7.4,
    volatile_acidity=0.70,
    citric_acid=0.00,
    residual_sugar=1.9,
    chlorides=0.076,
    free_sulfur_dioxide=11,
    total_sulfur_dioxide=34,
    density=0.9978,
    pH=3.51,
    sulphates=0.56,
    alcohol=9.4
)

prediction_value = example_prediction[0]
prediction_category = example_prediction[1]
prediction_confidence = example_prediction[2]

print(
    "\nPredicted Wine Quality:",
    prediction_value
)

print(
    "Quality Category:",
    prediction_category
)

if prediction_confidence is not None:

    print(
        "Prediction Confidence:",
        round(
            prediction_confidence,
            2
        ),
        "%"
    )


# ================================================================
# OPTIONAL USER INPUT PREDICTION
# ================================================================

def user_prediction():

    print("\n" + "=" * 80)
    print("NEW WINE QUALITY PREDICTION")
    print("=" * 80)

    try:

        fixed_acidity = float(
            input("Fixed Acidity: ")
        )

        volatile_acidity = float(
            input("Volatile Acidity: ")
        )

        citric_acid = float(
            input("Citric Acid: ")
        )

        residual_sugar = float(
            input("Residual Sugar: ")
        )

        chlorides = float(
            input("Chlorides: ")
        )

        free_sulfur_dioxide = float(
            input("Free Sulfur Dioxide: ")
        )

        total_sulfur_dioxide = float(
            input("Total Sulfur Dioxide: ")
        )

        density = float(
            input("Density: ")
        )

        pH = float(
            input("pH: ")
        )

        sulphates = float(
            input("Sulphates: ")
        )

        alcohol = float(
            input("Alcohol: ")
        )

        prediction = predict_wine_quality(
            fixed_acidity,
            volatile_acidity,
            citric_acid,
            residual_sugar,
            chlorides,
            free_sulfur_dioxide,
            total_sulfur_dioxide,
            density,
            pH,
            sulphates,
            alcohol
        )

        print("\nPrediction Result")

        print(
            "Predicted Quality:",
            prediction[0]
        )

        print(
            "Category:",
            prediction[1]
        )

        if prediction[2] is not None:

            print(
                "Confidence:",
                round(
                    prediction[2],
                    2
                ),
                "%"
            )

    except ValueError:

        print(
            "Invalid input. Please enter numbers only."
        )


# ================================================================
# SAVE FINAL MODEL
# ================================================================

joblib.dump(
    final_model,
    "models/wine_quality_model.pkl"
)

print(
    "\nFinal model saved to:"
)

print(
    "models/wine_quality_model.pkl"
)


# ================================================================
# TASK 17: FINAL MODEL ANALYSIS
# ================================================================

print("\n" + "=" * 80)
print("TASK 17: FINAL MODEL ANALYSIS")
print("=" * 80)

print(
    "\nMost influential feature according to Random Forest:",
    most_important_feature
)

print(
    "\nBest original algorithm:",
    best_model_name
)

print(
    "\nFinal selected algorithm:",
    final_model_name
)

print(
    "\nOriginal best F1:",
    round(
        original_best_f1,
        4
    )
)

print(
    "\nTuned model F1:",
    round(
        tuned_f1,
        4
    )
)

print(
    "\nMost confused quality pair:"
)

print(
    f"{actual_confused_quality} -> "
    f"{predicted_confused_quality}"
)

print("""
Final Analysis:

1. The quality classes are imbalanced.
2. Alcohol shows a noticeable relationship with wine quality.
3. Several features contain outliers.
4. Logistic Regression, SVM and KNN benefit from feature scaling.
5. Random Forest is generally less sensitive to feature scaling.
6. Neighboring quality classes can be difficult to distinguish.
7. Hyperparameter tuning uses cross-validation to search for better
   model configurations.
8. Better training performance does not automatically mean better
   generalization.
""")


# ================================================================
# TASK 18: FINAL CONCLUSION
# ================================================================

print("\n" + "=" * 80)
print("TASK 18: FINAL CONCLUSION")
print("=" * 80)

print(f"""
FINAL PROJECT CONCLUSION
========================

The Wine Quality Prediction System was developed using Machine
Learning as a multi-class classification problem.

The WineQT dataset was loaded and inspected. The dataset contains
chemical and physicochemical characteristics of wine and a quality
score that acts as the target variable.

The Id column was removed because it is only a unique identifier
and should not be used as a predictive feature.

Data cleaning included checking missing values, duplicate records,
data types and numerical validity.

Exploratory Data Analysis was performed using distributions,
boxplots and outlier analysis. The relationship between alcohol,
volatile acidity, sulphates, pH, citric acid and wine quality was
investigated.

Correlation analysis was performed to understand relationships
between numerical features and the target.

The dataset was separated into input features and target variable.
The data was divided into 80% training and 20% testing data using
random_state=42 and stratification.

Feature scaling was applied to algorithms where feature magnitude
can influence model performance.

Four Machine Learning algorithms were trained:

1. Logistic Regression
2. Random Forest
3. Support Vector Machine
4. K-Nearest Neighbors

The algorithms were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score

The best original model was:
{best_model_name}

The final selected model after comparison and tuning was:
{final_model_name}

Random Forest feature importance was analyzed to determine the
relative contribution of the chemical properties.

Hyperparameter tuning was performed using GridSearchCV with
5-fold cross-validation.

The final system can accept the chemical characteristics of a new
wine and return:

- Predicted Wine Quality
- Quality Category
- Prediction Confidence

Quality interpretation:

3-4  -> Poor
5    -> Average
6    -> Good
7-8  -> Excellent

This project demonstrates a complete Machine Learning workflow,
including data understanding, cleaning, EDA, correlation analysis,
feature preparation, model training, evaluation, feature
importance, model improvement, hyperparameter tuning and
prediction.

The system can potentially be used as a decision-support tool for
wine quality assessment and analysis.
""")


# ================================================================
# FINAL PROJECT SUMMARY
# ================================================================

print("\n" + "=" * 80)
print("PROJECT SUMMARY")
print("=" * 80)

print(
    "\nDataset Shape:",
    data.shape
)

print(
    "Most Common Quality:",
    most_common_quality
)

print(
    "Least Common Quality:",
    least_common_quality
)

print(
    "Most Important Feature:",
    most_important_feature
)

print(
    "Best Original Model:",
    best_model_name
)

print(
    "Final Model:",
    final_model_name
)

print(
    "Final Test Accuracy:",
    round(
        tuned_accuracy,
        4
    )
)

print(
    "Final Test F1 Score:",
    round(
        tuned_f1,
        4
    )
)

print("\nOutput folders:")

print("plots/   -> All graphs")

print("results/ -> Model comparison and feature importance")

print("models/  -> Trained final model")

print("\n" + "=" * 80)
print("ALL 18 TASKS COMPLETED SUCCESSFULLY")
print("=" * 80)


# ================================================================
# IMPORTANT:
# To manually enter a new wine and predict its quality,
# remove the # from the line below AFTER the complete project
# has finished running.
#
# user_prediction()
# ================================================================