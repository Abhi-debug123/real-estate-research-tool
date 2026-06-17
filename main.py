import streamlit as st
from rag import process_urls, generate_answer

st.title("Real Estate Research Tool")

URL1 = st.sidebar.text_input("URL 1")
URL2 = st.sidebar.text_input("URL 2")
URL3 = st.sidebar.text_input("URL 3")

placeholder = st.empty()

process_url_button = st.sidebar.button("Process URLs")

if process_url_button:
    urls = [url for url in [URL1, URL2, URL3] if url != '']
    if len(urls) == 0:
        placeholder.text("Please provide at least one valid URL")
    else:
        for status in process_urls(urls):
            placeholder.text(status)

query = st.text_input("Question")
if query:
    try:
        answer, sources = generate_answer(query)
        st.header("Answer:")
        st.write(answer)

        if sources:
            st.subheader("Sources:")
            for source in sources.split(","):
                st.write(source.strip())
    except RuntimeError as e:
        placeholder.text(str(e) + " — Please process URLs first!")