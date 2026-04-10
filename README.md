# End-to-End Machine Learning Pipelines: Adult Income & Forest Cover Type

##  Project Overview
Designed and evaluated multiple end-to-end machine learning pipelines on two real-world datasets: the Adult Income dataset (binary classification) and the Forest Cover Type dataset (multiclass classification). Completed full workflows including exploratory analysis, data cleaning, categorical encoding, scaling, feature engineering, model training, and hyperparameter tuning. Built and compared several models—Random Forests, SVMs, and Neural Networks—while applying techniques such as oversampling, PCA, grid search, and early stopping. Delivered a clear comparison of model performance across datasets of very different scales and complexity, demonstrating strong applied ML capability.

##  Repository Structure

* **`Adult_income_dataset.ipynb`**: Contains the complete pipeline (EDA, preprocessing, and model training) for the Adult Income binary classification task.
* **`Random forest CoverType.ipynb`**: Implementation of Random Forest classifiers for the Forest Cover Type dataset, including hyperparameter tuning.
* **`NN CoverType.ipynb`**: Baseline Artificial Neural Network (ANN) implementation for the multiclass Cover Type dataset.
* **`NN Early Stopping CoverType.ipynb`**: Advanced Neural Network approach incorporating Early Stopping callbacks to optimize training epochs and prevent model overfitting.
* **`Untitled.ipynb`**: Scratchpad/Exploratory notebook for initial data tests and model prototyping.
* **`Report.pdf`**: Comprehensive final report detailing the methodology, feature engineering choices, in-depth model comparisons, and final conclusions.

##  Datasets

1. **Adult Income Dataset**: 
   * **Task**: Binary Classification.
   * **Goal**: Predict whether a person makes over $50K a year based on census data (age, education, occupation, etc.).
2. **Forest Cover Type Dataset**:
   * **Task**: Multiclass Classification.
   * **Goal**: Predict the forest cover type (out of 7 distinct types) strictly from cartographic variables (elevation, slope, distance to hydrology, etc.).

##  Techniques & Methodology

To ensure robust model evaluation and performance, this project implements the following techniques:
* **Data Preprocessing:** Handled missing values, scaled numerical features, and applied categorical encoding (One-Hot/Label Encoding).
* **Feature Engineering & Dimensionality Reduction:** Utilized Principal Component Analysis (PCA) to reduce feature space complexity.
* **Imbalance Handling:** Applied oversampling techniques to ensure fair representation of minority classes.
* **Hyperparameter Optimization:** Leveraged Grid Search to systematically find the best parameters for tree-based models and SVMs.
* **Deep Learning Regularization:** Utilized Early Stopping during Neural Network training to halt training when validation metrics stopped improving.

##  Models Evaluated

* **Random Forests:** Used for baseline comparisons and handling non-linear relationships with high dimensionality.
* **Support Vector Machines (SVMs):** Evaluated for finding optimal decision boundaries in transformed feature spaces.
* **Neural Networks (Multi-Layer Perceptrons):** Built to capture complex patterns, utilizing specialized architectures for the massive Cover Type dataset.

##  Key Results
*(Note: Refer to `Report.pdf` for detailed visual graphs and complete confusion matrices).*

* **Adult Income Classification:** Achieved an accuracy of **[Insert %]** and an F1-score of **[Insert %]** using **[Insert Best Model]**.
* **Cover Type Classification:** Handled the high-dimensional multiclass challenge, peaking at an accuracy of **[Insert %]** with the **[Insert Best Model]**. Early stopping reduced training time by **[Insert %]** while maintaining generalizability.

##  Prerequisites & Setup

To run these notebooks locally, you will need the following libraries:
* Python 3.x
* Pandas & NumPy
* Scikit-Learn
* TensorFlow / Keras (for Neural Networks)
* Matplotlib & Seaborn
