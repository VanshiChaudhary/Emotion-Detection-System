# Emotion Detection System

## Project Overview
A machine learning-based application that detects human emotions from text using Natural Language Processing (NLP).

## Features
- Text-based emotion detection
- Six emotion categories: Joy, Fear, Anger, Love, Sadness, and Surprise
- Logistic Regression classification
- TF-IDF text vectorization
- Interactive Streamlit interface

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- NLTK
- Streamlit
- Jupyter Notebook

## Model
The application uses a trained Logistic Regression model with TF-IDF vectorization to classify text into six emotion categories.

## How to Run

1. Clone this repository.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Download NLTK stopwords:

   `python -c "import nltk; nltk.download('stopwords')"`

4. Run the application:

   `streamlit run app.py`

## Project Type
Machine Learning | Natural Language Processing | Text Classification