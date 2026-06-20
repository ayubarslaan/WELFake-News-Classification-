# WELFake News Classification

A machine learning project that classifies news articles as **Real** or **Fake** using the WELFake dataset.

## Objective

The goal of this project is to build and evaluate text-classification models that can distinguish between:

- `0` — Real News
- `1` — Fake News

The project uses article titles and article text to train machine learning models.

## Dataset

- Dataset: WELFake Dataset
- Total records: 72,134
- Features:
  - `title`
  - `text`
  - `label`

The dataset is nearly balanced:

- Fake news: 37,106 articles
- Real news: 35,028 articles

## Project Workflow

1. Load and explore the dataset
2. Handle missing values in title and text columns
3. Combine title and text into one `content` feature
4. Split data into training, validation, and test sets
5. Convert text into numerical features using TF-IDF Vectorizer
6. Train machine learning models
7. Tune Logistic Regression regularization
8. Evaluate the final model using accuracy, F1-score, classification report, and confusion matrix

## Train-Test Split

The dataset was split using stratified sampling:

| Dataset Split | Percentage |
|---|---:|
| Training Set | 70% |
| Validation Set | 15% |
| Test Set | 15% |

This helps prevent data leakage and keeps the class distribution consistent across all datasets.

## Models Used

### 1. Multinomial Naive Bayes

Used as a fast baseline model for text classification.

- Validation Accuracy: **88.05%**
- Test Accuracy: **87.72%**

### 2. Logistic Regression

Logistic Regression performed better than Naive Bayes.

- Default Logistic Regression Test Accuracy: **95.11%**
- Tuned Logistic Regression Test Accuracy: **96.60%**

The final model uses:

- TF-IDF Vectorizer
- Maximum features: 50,000
- Unigrams and bigrams
- Logistic Regression with `C = 10.0`

## Final Result

The final tuned Logistic Regression model achieved:

- **Test Accuracy: 96.60%**
- Strong performance for both real and fake news classification
- F1-score around **96% for real news** and **97% for fake news**

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Structure

```text
WELFake-News-Classification/
│
├── welfake_classification.ipynb
├── WELFake_Dataset.csv
├── welfake_confusion_matrix.png
├── README.md
└── requirements.txt
