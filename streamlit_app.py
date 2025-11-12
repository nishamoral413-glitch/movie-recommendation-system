import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

df = pd.read_csv(r"c:\Users\nisha\Downloads\hindi_movie_dataset_1000 (1).csv")
df.columns = [col.upper() for col in df.columns]
df['TITLE'] = df['TITLE'].fillna('')
df['GENRES'] = df['GENRES'].fillna('')
df['CAST'] = df['CAST'].fillna('')


st.title("🎬 Smart Movie Genre Predictor & Recommender")
st.markdown("Select a movie to predict its genre and recommend similar movies based on it.")
movie_titles = df['TITLE'].tolist()
selected_movie = st.selectbox("Choose a Movie", movie_titles)

def predict_genre(movie):
    genre = df[df['TITLE'] == movie]['GENRES'].values
    if len(genre) > 0:
        return genre[0]
    else:
        return "Unknown"
predicted_genre = predict_genre(selected_movie)
st.success(f"🎯 Predicted Genre: {predicted_genre}")

def recommend_movies_by_genre(predicted_genre, selected_title):
    filtered = df[df['GENRES'].str.lower() == predicted_genre.lower()]
    filtered = filtered[filtered['TITLE'] != selected_title]
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(filtered['TITLE'] + " " + filtered['CAST'])
    selected_row = df[df['TITLE'] == selected_title]
    selected_vector = tfidf.transform(selected_row['TITLE'] + " " + selected_row['CAST'])
    cosine_sim = cosine_similarity(selected_vector, tfidf_matrix).flatten()
    top_indices = cosine_sim.argsort()[::-1][:5]

    return filtered.iloc[top_indices]

recommended_df = recommend_movies_by_genre(predicted_genre, selected_movie)

st.subheader("🍿 Recommended Movies:")

for idx, row in recommended_df.iterrows():
    st.markdown(f"*🎬 {row['TITLE']}*")
    st.markdown(f"👥 Cast: {row['CAST']}")
    st.markdown(f"🎭 Genre: {row['GENRES']}")
    st.markdown("---")


