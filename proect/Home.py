import streamlit as st
st.set_page_config(page_title="Мини-проект", page_icon=" ", layout="wide")
st.title("Курсы валют")
st.write("Выберите страницу в боковом меню слева.")
st.markdown(
"""
- **Curs** — курс валют из открытого API
- **SaveHistory** — курсы валют сохранённые в базе данных SQLite
- **Model** — модель машинного обучения
"""
)