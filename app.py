"""Web chat for the RAG support agent.

Run it with: streamlit run app.py
It opens in your browser at http://localhost:8501
"""

import streamlit as st

from agent import agent

st.set_page_config(page_title="Support agent")

st.title("Support agent")
st.write("Ask me about tickets and knowledge base articles. I look things up before I answer.")

# The chat history lives here, so it survives each rerun of this script.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show the conversation so far.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# The box at the bottom where you type.
if question := st.chat_input("Ask a support question"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Send the whole conversation so far, so the agent remembers
    # what was already asked.
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    result = agent.invoke({"messages": history})
    answer = result["messages"][-1].content

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
