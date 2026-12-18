
# Multi-Sensor Based Driver Behaviour Analysis Using Smartphone

## Project Overview

This project explores the use of smartphone-based sensor data and machine learning techniques to classify driving behaviour into three categories:

- Slow
- Normal
- Aggressive

The system uses accelerometer and gyroscope readings collected from a smartphone to identify driving patterns. It combines time-domain and frequency-domain feature engineering with machine learning and deep learning models.

The project also incorporates Explainable AI (XAI) using SHAP to understand which sensor-derived features contribute most to model predictions.

## Objectives

- Analyse smartphone accelerometer and gyroscope sensor readings.
- Perform data cleaning, preprocessing and exploratory data analysis.
- Extract meaningful time-domain and frequency-domain features.
- Address class imbalance using SMOTE.
- Compare traditional machine learning algorithms with a CNN-LSTM architecture.
- Evaluate model performance using multiple classification metrics.
- Interpret model predictions using SHAP explainability.

## Dataset

The study uses a publicly available Driving Behaviour Dataset referenced in the project report (Popescu & Ion, 2022).

**Dataset characteristics:**
- 6,728 timestamped observations after combining the training and testing files.
- Six sensor channels: accelerometer X, Y, Z and gyroscope X, Y, Z.
- Three target classes: Slow, Normal and Aggressive.
- Eight original columns, including timestamp and class label.

The recordings were collected using an Android application on a Samsung Galaxy S21 smartphone.

Please refer to the original dataset source for access and usage permissions.

## Methodology

### 1. Data Preprocessing
- Combined and inspected the sensor datasets.
- Checked for missing values and duplicate records.
- Encoded categorical driving behaviour labels.
- Analysed sensor distributions and feature correlations.
- Applied SMOTE to address class imbalance in the training data.

### 2. Feature Engineering

Extracted additional features from the raw sensor readings, including:

- Accelerometer and gyroscope magnitude.
- Statistical measures such as mean and standard deviation.
- Fast Fourier Transform (FFT) frequency-domain features.
- Discrete Wavelet Transform (DWT) energy features.
- Rolling-window-based sensor descriptors.

The engineered dataset contained 40 columns.

### 3. Machine Learning Models

Five classification approaches were implemented and compared:

1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM)
4. K-Nearest Neighbours (KNN)
5. Hybrid CNN-LSTM Deep Learning Model

The CNN-LSTM model incorporated an adaptive variance-based rolling window to capture temporal patterns in sensor readings.

### 4. Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrices

### 5. Explainable AI

SHAP (SHapley Additive exPlanations) was applied to interpret model predictions and investigate the contribution of engineered sensor features.

## Results

The following results were reported in the project evaluation:

| Model | Accuracy | F1-score |
|---|---:|---:|
| Logistic Regression | 68.13% | 67.85% |
| Random Forest | 98.67% | 98.66% |
| SVM | 79.64% | 79.42% |
| KNN | 82.02% | 82.07% |
| CNN-LSTM | 78.85% | 78.53% |

Random Forest achieved the strongest overall performance among the evaluated models.

The CNN-LSTM model did not outperform the traditional machine learning approaches in this experiment.

## Key Findings

- Engineered time-domain and frequency-domain features provided useful information for distinguishing driving behaviour.
- Random Forest achieved the highest reported classification performance.
- SMOTE was used to address class imbalance during model training.
- SHAP provided an additional interpretability layer for understanding feature contributions.
- The CNN-LSTM results highlighted the importance of model architecture and training configuration when working with limited sensor data.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Imbalanced-learn
- SciPy
- PyWavelets
- SHAP
- Matplotlib
- Seaborn
- Google Colab
- Jupyter Notebook

## Repository Structure

```text
driving-behaviour-classification/
│
├── train.ipynb
├── README.md
└── requirements.txt
```

Additional documentation, visualisations and reproducibility instructions may be added as the repository is organised.

## Limitations and Future Improvements

- The dataset was collected using a single smartphone model.
- Further validation across different devices, drivers and driving environments is needed.
- The CNN-LSTM architecture could benefit from further tuning and experimentation.
- Additional testing on independent datasets would help assess generalisation.
- Future work could explore real-time smartphone-based driving behaviour monitoring.


## Results and Visualisations

### Model Evaluation

The project evaluates five classification approaches for identifying Slow, Normal and Aggressive driving behaviour:

- Logistic Regression
- K-Nearest Neighbours (KNN)
- Support Vector Machine (SVM)
- Random Forest
- Hybrid CNN-LSTM

### Confusion Matrices

#### Random Forest
![Random Forest Confusion Matrix](results/RANDOMFOREST.png)

#### Support Vector Machine
![SVM Confusion Matrix](results/SVM.png)

#### Logistic Regression
![Logistic Regression Confusion Matrix](results/LOGISTIC.png)

#### K-Nearest Neighbours
![KNN Confusion Matrix](results/KNN.png)

#### CNN-LSTM
![CNN-LSTM Confusion Matrix](results/CNNLSTM.png)

### Explainable AI – SHAP

SHAP was used to interpret the Random Forest model and examine the contribution of sensor-derived features to its predictions.

![SHAP Feature Importance](results/SHAP.png)

### Feature Correlation

![Feature Correlation Heatmap](results/output.png)

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras
- Imbalanced-learn (SMOTE)
- SciPy
- PyWavelets
- SHAP
- Matplotlib and Seaborn

## Repository Structure

- `train.ipynb` – Project implementation and model evaluation.
- `requirements.txt` – Required Python libraries.
- `results/` – Model evaluation and explainability visualisations.


## Author

**Puppala Nithin**

MSc Data Science and Analytics  
Munster Technological University, Ireland

GitHub: https://github.com/puppalanithin

---

*This repository documents an academic research project on smartphone-based driving behaviour classification and explainable machine learning.*
