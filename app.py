import streamlit as st
from generator import generate_answer
from load_documents import get_vectordb

st.title("📄 Multi File RAG Chatbot")

uploaded_files = st.file_uploader(
    "Upload Files",
    type=[
        "pdf",
        "txt",
        "xlsx",
        "jpg",
        "jpeg",
        "png"
    ],
    accept_multiple_files=True
)

if uploaded_files:

    if "collection" not in st.session_state:

        with st.spinner("Processing files..."):
            st.session_state.collection = get_vectordb(
                uploaded_files
            )

        st.success(
            "Files processed successfully!"
        )

    if "history" not in st.session_state:
        st.session_state.history = []

    # Display chat history
    for msg in st.session_state.history:

        with st.chat_message(msg["role"]):
            st.markdown(msg["message"])

    question = st.chat_input(
        "Ask a question"
    )

    if question:

        # User Message
        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.history.append(
            {
                "role": "user",
                "message": question
            }
        )

        # Assistant Response
        with st.chat_message("assistant"):

            with st.spinner(
                "AI is thinking..."
            ):

                answer, context = generate_answer(
                    question,
                    st.session_state.history[-4:],
                    st.session_state.collection
                )

                st.markdown(answer)

                with st.expander(
                    "Source Context"
                ):
                    st.write(context)

        st.session_state.history.append(
            {
                "role": "assistant",
                "message": answer
            }
        )