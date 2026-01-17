# NLP-Based App Rating Prediction

## Problem Overview
This project focuses on predicting app ratings (1–5 stars) using user review text from a Google Play Store dataset. The task involves applying Natural Language Processing (NLP) techniques and machine learning models to classify user sentiment and predict ratings accurately.

## Dataset
- Train dataset: Contains user reviews with corresponding star ratings.
- Test dataset: Contains user reviews without ratings.
- Text fields used: Review Title and Review Text.

## Approach
1. Performed text preprocessing including lowercasing, removal of URLs, punctuation, and extra spaces.
2. Combined review title and review text to capture richer contextual information.
3. Converted text into numerical features using TF-IDF vectorization with unigrams and bigrams.
4. Trained and evaluated multiple machine learning models using weighted F1-score.
5. Selected the best-performing model for final prediction.

## Feature Extraction
- TF-IDF Vectorizer
- n-gram range: (1, 2)
- max features: 20,000

## Model & Evaluation
- Baseline Model: Logistic Regression (Weighted F1 = 0.676)
- Final Model: Linear SVM (Weighted F1 = 0.722)
- Evaluation Metric: Weighted F1-Score

Linear SVM was selected as the final model due to its superior performance on high-dimensional sparse text data.

## Files in Repository
- `src/nlp_rating_prediction.ipynb` – Complete NLP pipeline and model training
- `predictions.csv` – Final predictions for the test dataset
- `requirements.txt` – Required Python libraries

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
