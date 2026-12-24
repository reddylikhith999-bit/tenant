
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
import os


# =========================================
# 1. CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent

# Load environment variables before importing rag.py
load_dotenv(BASE_DIR / ".env", override=True)

# Import after loading .env
from rag import answer_query


st.set_page_config(
    page_title="Tenant RAG Advisor",
    page_icon="⚖️",
    layout="centered"
)


# =========================================
# 2. APPLICATION HEADER
# =========================================

st.title("⚖️ Tenant RAG Advisor")

st.caption(
    "Ask questions about India's Model Tenancy Act, 2021. "
    "Answers are grounded in your uploaded tenancy documents."
)


# =========================================
# 3. SIDEBAR SETTINGS
# =========================================

with st.sidebar:

    st.header("⚙️ Settings")

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=5,
        help="Controls how many document chunks are retrieved."
    )

    use_gemini = st.toggle(
        "Enable Gemini AI",
        value=True,
        help="Turn off to use the fallback answer generation."
    )

    st.divider()

    st.markdown("### Technology")

    st.write("🧠 BGE Embeddings")
    st.write("🔎 Qdrant Vector Database")
    st.write("🤖 Gemini AI")
    st.write("🌐 Streamlit")

    st.divider()

    # API key status
    if os.getenv("GEMINI_API_KEY"):
        st.success("Gemini API key detected")
    else:
        st.warning("Gemini API key not detected")

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()


# =========================================
# 4. CHAT HISTORY INITIALIZATION
# =========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================
# 5. WELCOME MESSAGE
# =========================================

if not st.session_state.messages:

    st.info(
        "Welcome to Tenant RAG Advisor! "
        "Ask a question about India's Model Tenancy Act, 2021."
    )

    st.markdown("### 💡 Example Questions")

    example_questions = [
        "What is the Model Tenancy Act, 2021?",
        "What are the responsibilities of a landlord?",
        "What are the responsibilities of a tenant?",
        "What is a security deposit?",
        "What is the role of the Rent Authority?",
        "How can a tenancy agreement be terminated?"
    ]

    for question in example_questions:
        st.markdown(f"- {question}")


# =========================================
# 6. DISPLAY CHAT HISTORY
# =========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            chunks = message.get("chunks", [])

            if chunks:

                with st.expander(
                    f"📚 Retrieved Sources ({len(chunks)})"
                ):

                    for index, chunk in enumerate(chunks, start=1):

                        st.markdown(
                            f"**{index}. {chunk.get('section', 'Unknown section')}**"
                        )

                        st.caption(
                            f"Similarity: {chunk.get('score', 0):.3f}"
                        )

                        st.caption(
                            f"Source: {chunk.get('source', 'Unknown')}"
                        )

                        st.markdown(
                            chunk.get("text", "")
                        )

                        if index < len(chunks):
                            st.divider()


# =========================================
# 7. CHAT INPUT
# =========================================

prompt = st.chat_input(
    "Ask your tenancy question..."
)


# =========================================
# 8. PROCESS USER QUESTION
# =========================================

if prompt:

    # Display user question
    with st.chat_message("user"):
        st.markdown(prompt)

    # Save user question
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Generate assistant answer
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching tenancy documents and generating your answer..."
        ):

            try:

                result = answer_query(
                    query=prompt,
                    top_k=top_k,
                    use_gemini=use_gemini
                )

                answer = result["answer"]
                chunks = result["chunks"]

                # Display answer
                st.markdown("### 🤖 Answer")

                st.markdown(answer)

                # Display retrieved sources
                if chunks:

                    with st.expander(
                        f"📚 Retrieved Sources ({len(chunks)})"
                    ):

                        for index, chunk in enumerate(chunks, start=1):

                            st.markdown(
                                f"**{index}. {chunk.get('section', 'Unknown section')}**"
                            )

                            st.caption(
                                f"Similarity: {chunk.get('score', 0):.3f}"
                            )

                            st.caption(
                                f"Source: {chunk.get('source', 'Unknown')}"
                            )

                            st.markdown(
                                chunk.get("text", "")
                            )

                            if index < len(chunks):
                                st.divider()

                else:

                    st.warning(
                        "No relevant document sources were retrieved."
                    )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "chunks": chunks
                })

            except Exception as exc:

                error_message = (
                    "An error occurred while processing your question.\n\n"
                    f"**Error:** `{exc}`"
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "chunks": []
                })


# =========================================
# 9. FOOTER
# =========================================

st.divider()

st.caption(
    "Powered by Qdrant, BGE Embeddings, Gemini AI and Streamlit. "
    "Educational information only. Verify legal provisions "
    "against applicable official legislation and state rules."
)


