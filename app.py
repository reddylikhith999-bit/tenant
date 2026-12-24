
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag import answer_query


# =========================================
# 1. CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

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
        value=5
    )

    use_gemini = st.toggle(
        "Enable Gemini AI",
        value=True
    )

    st.divider()

    st.markdown("### Technology")

    st.write("🧠 BGE Embeddings")
    st.write("🔎 Qdrant Vector Database")
    st.write("🤖 Gemini AI")
    st.write("🌐 Streamlit")


# =========================================
# 4. CHAT HISTORY
# =========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================
# 5. DISPLAY CHAT HISTORY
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

                    for index, chunk in enumerate(
                        chunks,
                        start=1
                    ):

                        st.markdown(
                            f"**{index}. {chunk['section']}**"
                        )

                        st.caption(
                            f"Similarity: {chunk['score']:.3f}"
                        )

                        st.caption(
                            f"Source: {chunk['source']}"
                        )

                        st.markdown(chunk["text"])

                        if index < len(chunks):
                            st.divider()


# =========================================
# 6. CHAT INPUT
# =========================================

prompt = st.chat_input(
    "Ask your tenancy question..."
)


# =========================================
# 7. PROCESS USER QUESTION
# =========================================

if prompt:

    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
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

                        for index, chunk in enumerate(
                            chunks,
                            start=1
                        ):

                            st.markdown(
                                f"**{index}. {chunk['section']}**"
                            )

                            st.caption(
                                f"Similarity: {chunk['score']:.3f}"
                            )

                            st.caption(
                                f"Source: {chunk['source']}"
                            )

                            st.markdown(chunk["text"])

                            if index < len(chunks):
                                st.divider()

                else:

                    st.info(
                        "No relevant document sources were retrieved."
                    )

                # Save assistant message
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
# 8. CLEAR CHAT
# =========================================

with st.sidebar:

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# =========================================
# 9. FOOTER
# =========================================

st.divider()

st.caption(
    "Powered by Qdrant, BGE Embeddings, Gemini AI and Streamlit. "
    "Educational information only. Verify legal provisions "
    "against applicable official legislation and state rules."
)


