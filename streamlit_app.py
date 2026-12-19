import streamlit as st
import requests


API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Advanced RAG Platform",
    page_icon="🤖",
    layout="wide"
)

st.title("Advanced RAG Platform")
st.caption("Hybrid Retrieval-Augmented Generation")

tab1, tab2 = st.tabs(["Upload Documents", "Ask Questions"])


with tab1:

    st.subheader("Upload your documents")

    uploaded_file = st.file_uploader(
        "Choose PDF, TXT, DOCX or CSV",
        type=["pdf", "txt", "docx", "csv"]
    )

    if uploaded_file:

        if st.button("Process Document"):

            with st.spinner("Processing document..."):

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue()
                    )
                }

                response = requests.post(
                    f"{API_URL}/ingest",
                    files=files,
                    timeout=300
                )

                if response.ok:
                    st.success("Document processed successfully!")
                    st.json(response.json())
                else:
                    st.error(response.text)


with tab2:

    st.subheader("Ask questions from your documents")

    question = st.text_area(
        "Enter your question"
    )

    if st.button("Generate Answer"):

        if question.strip():

            with st.spinner("Searching and generating answer..."):

                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=300
                )

                if response.ok:

                    result = response.json()

                    st.markdown("### Answer")
                    st.write(result["answer"])

                    st.markdown("### Retrieved Sources")

                    for i, source in enumerate(result["sources"]):

                        with st.expander(
                            f"Source {i + 1}: {source['metadata']['filename']}"
                        ):
                            st.write(source["text"])
                            st.write(source.get("rrf_score", ""))

                else:
                    st.error(response.text)

        else:
            st.warning("Please enter a question.")
