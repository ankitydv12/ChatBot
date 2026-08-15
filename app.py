"""
app.py
------
Simple Streamlit chat UI. Memory is handled internally by rag_chain.py —
this file just keeps the message list and displays it.

Run:
    streamlit run app.py
"""

import streamlit as st
from rag_chain import get_answer, get_known_policies

st.set_page_config(page_title="Coforge HR Policy Assistant")
st.title("Coforge HR Policy Assistant")
st.caption("Answers are based only on the available India HR policy documents.")

with st.sidebar:
    st.subheader("Available policies")
    for policy in get_known_policies():
        st.write(f"- {policy}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Ask about an HR policy...")

if user_input:
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer, detected_policy = get_answer(
                    user_input, st.session_state.messages[:-1]
                )
            st.write(answer)
            if detected_policy:
                st.caption(f"Searched policy: {detected_policy}")
        except Exception as error:
            answer = "The assistant could not process this request. Please try again."
            st.error(answer)
            st.caption(f"Technical detail: {type(error).__name__}: {error}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
