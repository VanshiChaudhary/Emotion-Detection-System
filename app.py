import streamlit as st
import numpy as np
import pickle
import pandas as pd

import nltk
from nltk.stem import PorterStemmer
import re

# Custom functions

stopwords = set(nltk.corpus.stopwords.words('english'))
def clean_text(text):
    stemmer = PorterStemmer()
    text = re.sub('[^a-zA-Z]' , " " , text)
    text = text.lower()
    text = text.split()
    text = [stemmer.stem(word) for word in text if word not in stopwords]
    return " ".join(text)

def prediction(input_text):
    cleaned_text = clean_text(input_text)
    input_vectorized = tfidf_vectorizer.transform([cleaned_text])

    prediction_label = model.predict(input_vectorized)[0]
    predicted_emotion = lb.inverse_transform([prediction_label])[0]
    label = np.max(model.predict(input_vectorized))

    return predicted_emotion, label

model = pickle.load(open('logistic_regression.pkl', 'rb'))
lb = pickle.load(open('label_encoder.pkl', 'rb'))
tfidf_vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

# CSS for styling
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://wallpapers.com/images/hd/emotions-background-tolibu330h6pg9it.jpg");
        background-size: cover;
        background-position : center;
        opacity: 0.7;
    }
    .main {
        background-color: #f5f5f5;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0px 0px 10px rgba(0, 0, 0, 0.1);
        max-width: 800px;
        margin: auto;
        opacity: 0.9;
    }
    .title {
        font-family: 'Arial', sans-serif;
        color: #2c3e50;
        text-align: center;
        font-size: 45px;
    }
    .subtitle {
        font-family: 'Arial', sans-serif;
        color: #7f8c8d;
        text-align: center;
    }
    .input-box {
        width: 100%;
        padding: 10px;
        margin: 20px 0;
        box-sizing: border-box;
        border: 2px solid #ccc;
        border-radius: 5px;
    }
    .button {
        background-color: #2980b9;
        color: white;
        padding: 10px 20px;
        border: none;
        border-radius: 5px;
        cursor: pointer;
        text-align: center;
        display: block;
        margin: auto;
    }
    .button:hover {
        background-color: #3498db;
    }
    .result {
        font-family: 'Arial', sans-serif;
        color: #34495e;
        text-align: center;
        font-size: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# App
# st.markdown("<div class='main'>", unsafe_allow_html=True)
st.markdown("<h1 class='title'>Six Human Emotions Detection App</h1>", unsafe_allow_html=True)
# st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>['Joy', 'Fear', 'Anger', 'Love', 'Sadness', 'Surprise']</p>", unsafe_allow_html=True)
# st.markdown("<hr>", unsafe_allow_html=True)

input_text = st.text_input("Write your text here!", key='input_text')

if st.button("Predict", key='predict_button'):
    predicted_emotion, label = prediction(input_text)
    st.markdown(f"<p class='result'><b>Predicted Emotion:</b> {predicted_emotion}</p>", unsafe_allow_html=True)
    st.markdown(f"<p class='result'><b>Predicted Label:</b> {label}</p>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
