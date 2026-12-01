# wine-quality-prediction
Wine Quality Prediction using Machine Learning algorithms such as Logistic Regression, Random Forest, SVM, and KNN. Includes data preprocessing, exploratory data analysis, model training, evaluation, and performance comparison using Python.
# WINE QUALITY PREDICTION USING MACHINE LEARNING

## 1. Project Overview – Wine Quality Prediction

**What is Wine Quality Prediction?**

Wine Quality Prediction is a Machine Learning project that predicts the quality of wine based on its physicochemical properties.

Wine quality can be influenced by several chemical characteristics, such as:

- Alcohol content
- Fixed acidity
- Volatile acidity
- Citric acid
- Residual sugar
- Chlorides
- Free sulfur dioxide
- Total sulfur dioxide
- Density
- pH
- Sulphates

**Objective:**

The main objective is to develop a Machine Learning model that predicts wine quality scores based on the chemical properties of wine.

**Dataset Details:**

- Dataset: WineQT.csv
- Total records: 1,143
- Original columns: 13
- Input features: 11
- Target variable: Quality

**Example:**

A wine manufacturer provides chemical measurements of a wine sample. The trained Machine Learning model analyzes these measurements and predicts its quality score.

---

## 2. Machine Learning Algorithms

**What is Machine Learning?**

Machine Learning is a branch of Artificial Intelligence that enables computers to learn patterns from data and make predictions without explicitly programming every decision.

This project implements four Machine Learning classification algorithms.

### A. Logistic Regression

**Definition:**

Logistic Regression is a supervised Machine Learning algorithm used for classification.

Although its name contains regression, it is commonly used to classify data into categories.

**How does it work?**

1. Takes input features.
2. Learns relationships between features and target classes.
3. Calculates class probabilities.
4. Predicts the most likely class.

**In this project:**

- Uses StandardScaler.
- Uses LogisticRegression.
- Maximum iterations: 2,000.

### B. Random Forest Classifier

**Definition:**

Random Forest is an ensemble Machine Learning algorithm that combines multiple decision trees to make predictions.

**How does it work?**

1. Creates multiple decision trees.
2. Each tree makes a prediction.
3. Combines predictions through voting for classification.
4. Produces the final predicted class.

**In this project:**

- Number of trees: 300.
- Class weighting: Balanced.
- Random state: 42.

### C. Support Vector Machine (SVM)

**Definition:**

SVM is a supervised Machine Learning algorithm that identifies decision boundaries to separate different classes.

**How does it work?**

1. Takes training data.
2. Finds decision boundaries between classes.
3. Uses support vectors to determine the boundaries.
4. Classifies new observations.

**In this project:**

- Uses SVC.
- Uses StandardScaler.
- Probability estimation is enabled.

### D. K-Nearest Neighbors (KNN)

**Definition:**

KNN is a supervised Machine Learning algorithm that predicts the class of a new observation based on its nearest data points.

**How does it work?**

1. Takes a new wine sample.
2. Calculates distances from existing samples.
3. Identifies the nearest neighbors.
4. Uses majority voting to predict the quality class.

**In this project:**

- Number of neighbors: 5.
- Uses StandardScaler.

### Algorithm Comparison

| Algorithm | Main Concept |
|---|---|
| Logistic Regression | Probability-based classification |
| Random Forest | Multiple decision trees |
| SVM | Decision boundaries |
| KNN | Nearest neighbors |

---

## 3. Data Preprocessing

**What is Data Preprocessing?**

Data preprocessing is the process of preparing raw data before providing it to a Machine Learning algorithm.

Real-world datasets may contain:

- Missing values
- Duplicate records
- Incorrect data types
- Unnecessary columns
- Different feature scales

**Preprocessing Operations:**

| Operation | Explanation |
|---|---|
| Load Dataset | Read CSV using Pandas |
| Remove ID | Remove unnecessary identifier column |
| Convert Data Types | Convert columns into numerical format |
| Missing Value Handling | Remove rows containing missing or invalid values |
| Duplicate Handling | Identify and remove duplicate records |
| Feature Separation | Separate input features and target |
| Feature Scaling | Standardize selected algorithm inputs |

### StandardScaler

Different features have different measurement ranges.

For example:
- Alcohol may range around 8–15.
- Sulphates may have values around 0.3–2.

StandardScaler transforms features to have approximately zero mean and unit variance.

**Formula:**

z = (x - μ) / σ

Where:

- x = Original value
- μ = Mean
- σ = Standard deviation

**Why do we use StandardScaler?**

It ensures that features with larger numerical values do not disproportionately influence distance-based or scale-sensitive algorithms.

In this project, StandardScaler is used for:

- Logistic Regression
- SVM
- KNN

Random Forest does not require this scaling in the implementation.

---

## 4. Exploratory Data Analysis (EDA)

**What is EDA?**

Exploratory Data Analysis is the process of understanding and analyzing a dataset before building a Machine Learning model.

EDA helps us understand:

- Data distribution
- Relationships between variables
- Outliers
- Patterns
- Trends
- Data quality

### EDA Techniques Used

**1. Wine Quality Distribution**

Understand how many wine samples belong to each quality score using a count plot.

**2. Numerical Feature Distribution**

Use histograms to understand the distribution of individual chemical properties.

**3. Alcohol vs Quality**

Use boxplots to examine how alcohol content varies across different wine quality scores.

**4. Correlation Analysis**

Use a correlation heatmap to identify relationships between different numerical features.

**5. Outlier Detection**

Use boxplots to identify unusually high or low values.

### Additional EDA Analysis

- Volatile acidity vs quality
- Sulphates vs quality
- pH vs quality
- Citric acid vs quality

**Why is EDA important?**

EDA helps identify important patterns, understand the dataset, detect potential data issues, and make better decisions before model development.

---

## 5. Model Training

**What is Model Training?**

Model training is the process of teaching a Machine Learning algorithm to identify patterns from historical data.

### Train-Test Split

The dataset is divided into two parts:

- Training dataset: 80%
- Testing dataset: 20%

**Training Dataset:**

Used to teach the algorithm and learn patterns.

**Testing Dataset:**

Used to evaluate the trained model using unseen samples.

### Python Function

train_test_split()

**Parameters:**

- test_size = 0.20
- random_state = 42
- stratify = y

**What is Stratification?**

Stratification helps maintain approximately the same quality-class proportions in both training and testing datasets.

**Why do we split the dataset?**

To evaluate how well a trained model performs on data that it has not previously seen.

---

## 6. Model Evaluation

**What is Model Evaluation?**

Model evaluation measures how well a trained Machine Learning model performs on unseen data.

This project uses four evaluation metrics.

### A. Accuracy

Accuracy measures the proportion of correctly predicted samples.

Formula:

Accuracy = Correct Predictions / Total Predictions

Example:

If a model correctly predicts 60 out of 100 samples, its accuracy is 60%.

### B. Precision

Precision measures how many predicted positive or class observations are actually correct.

It helps understand the reliability of predictions for each class.

Formula:

Precision = TP / (TP + FP)

### C. Recall

Recall measures how many actual observations of a class are correctly identified by the model.

It helps understand how many actual cases the model successfully detects.

Formula:

Recall = TP / (TP + FN)

### D. F1 Score

F1 Score is the harmonic mean of precision and recall.

Formula:

F1 = 2 × (Precision × Recall) / (Precision + Recall)

It balances precision and recall.

**In this project:**

Precision, recall, and F1 Score are calculated using weighted averaging to account for the different numbers of samples in each quality class.

---

## 7. Model Performance Comparison

**What is Performance Comparison?**

Performance comparison means comparing different trained algorithms using evaluation metrics to understand which model performs better.

### Recorded Model Results

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| Logistic Regression | 59.80% | 57.72% |
| Random Forest | 57.35% | 56.24% |
| SVM | 60.29% | 58.11% |
| KNN | 55.88% | 54.98% |
| Tuned SVM | 60.29% | 58.11% |

**Best Recorded Model: SVM**

- Accuracy: 60.29%
- Weighted F1 Score: 58.11%

### Evaluation Visualizations

The project includes:

- Classification reports
- Confusion matrix
- Model comparison bar chart

### What is a Confusion Matrix?

A confusion matrix compares actual classes against predicted classes.

It helps identify:

- Correct predictions
- Incorrect predictions
- False positives
- False negatives
- Classes that the model confuses

---

## 8. Python Libraries and Technologies

Python is the primary programming language used to develop this project.

| Library | Purpose |
|---|---|
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms and evaluation |
| Joblib | Saving trained models |

---

## 9. Complete Project Workflow

The project follows these steps:

1. Dataset Collection – Load WineQT.csv.
2. Data Preprocessing – Clean data, handle duplicates, and prepare features.
3. Exploratory Data Analysis – Analyze distributions, correlations, and patterns.
4. Train-Test Split – Divide data into 80% training and 20% testing.
5. Model Training – Train Logistic Regression, Random Forest, SVM, and KNN.
6. Model Evaluation – Evaluate using accuracy, precision, recall, and F1 Score.
7. Model Comparison – Compare model performance.
8. Final Model – Save the trained model using Joblib.

---
