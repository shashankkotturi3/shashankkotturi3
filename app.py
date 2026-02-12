import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.title("📚 Book Recommendation System")

# ================= LOAD DATA =================
@st.cache_data
def load_data():
    books = pd.read_csv("Books.csv", encoding="latin-1")
    ratings = pd.read_csv("Ratings.csv", encoding="latin-1")

    # remove space issues
    books.columns = books.columns.str.strip()
    ratings.columns = ratings.columns.str.strip()

    # merge
    ratings_with_name = ratings.merge(books, on="ISBN")

    # active users (>200 ratings)
    active_users = ratings_with_name.groupby("User-ID").count()["Book-Rating"] > 200
    active_users = active_users[active_users].index
    filtered_ratings = ratings_with_name[
        ratings_with_name["User-ID"].isin(active_users)
    ]

    # popular books (>=50 ratings)
    popular_books = filtered_ratings.groupby("Book-Title").count()["Book-Rating"] >= 50
    popular_books = popular_books[popular_books].index

    final_ratings = filtered_ratings[
        filtered_ratings["Book-Title"].isin(popular_books)
    ]

    # pivot table
    book_pivot = final_ratings.pivot_table(
        index="Book-Title",
        columns="User-ID",
        values="Book-Rating"
    )

    book_pivot.fillna(0, inplace=True)

    # similarity
    similarity_scores = cosine_similarity(book_pivot)

    # book image mapping
    book_info = final_ratings.drop_duplicates("Book-Title")[["Book-Title", "Image-URL-M"]]
    book_info.set_index("Book-Title", inplace=True)

    return book_pivot, similarity_scores, book_info


book_pivot, similarity_scores, book_info = load_data()

# ================= RECOMMEND FUNCTION =================
def recommend_book(book_name):
    if book_name not in book_pivot.index:
        return []

    index = np.where(book_pivot.index == book_name)[0][0]

    similar_items = sorted(
        list(enumerate(similarity_scores[index])),
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    recommended_books = []

    for i in similar_items:
        title = book_pivot.index[i[0]]

        if title in book_info.index:
            img_url = book_info.loc[title, "Image-URL-M"]
        else:
            img_url = None

        recommended_books.append((title, img_url))

    return recommended_books


# ================= UI =================
book_list = book_pivot.index.values
selected_book = st.selectbox("Select a book", book_list)

if st.button("Recommend"):
    results = recommend_book(selected_book)

    st.subheader("Recommended Books")

    # create columns (5 books → 5 columns)
    cols = st.columns(len(results))

    # show side by side
    for col, (title, img) in zip(cols, results):
        with col:
            if img:
                st.image(img, use_container_width=True)
            else:
                st.write("No image")

            # title below image
            st.markdown(
                f"<p style='text-align:center; font-weight:bold'>{title}</p>",
                unsafe_allow_html=True
            )
