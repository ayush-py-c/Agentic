
import streamlit as st
import uuid
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Legal Document Assistant",
    page_icon="⚖️",
    layout="centered",
)

st.title("⚖️ Legal Document Assistant")
st.caption(
    "AI-powered assistant for paralegals and junior lawyers — "
    "answers questions from a curated legal knowledge base covering contracts, "
    "deeds, agreements, and remedies under Indian law."
)

#Load models and KB (cached) 
@st.cache_resource
def load_agent():
    from agent import build_graph, _get_collection, DOCUMENTS
    collection = _get_collection()   
    app        = build_graph()
    return app, collection, DOCUMENTS

try:
    agent_app, collection, DOCUMENTS = load_agent()
    st.success(f"✅ Knowledge base loaded — {collection.count()} documents")
except Exception as e:
    st.error(f"Failed to load agent: {e}")
    st.stop()

# Session state 
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]

# Sidebar 
with st.sidebar:
    st.header("About")
    st.write(
        "This assistant helps paralegals and junior lawyers understand "
        "legal documents quickly. Ask about contract clauses, legal "
        "remedies, registration requirements, and more — all grounded in "
        "the knowledge base below."
    )
    st.caption(f"Session ID: {st.session_state.thread_id}")
    st.divider()
    st.write("**Topics covered:**")
    for d in DOCUMENTS:
        st.write(f"• {d['topic']}")
    st.divider()
    if st.button("🗑️ New conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.rerun()
    st.divider()
    st.caption(
        "⚠️ This tool explains what documents say. It is not legal advice. "
        "Always consult a qualified lawyer for your specific situation."
    )

#Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input 
if prompt := st.chat_input("Ask about an NDA, sale deed, employment contract…"):
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Analysing your question…"):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = agent_app.invoke({"question": prompt}, config=config)
            answer = result.get("answer", "Sorry, I could not generate an answer.")
        st.write(answer)

        # Show quality metadata
        faith   = result.get("faithfulness", 0.0)
        sources = result.get("sources", [])
        route   = result.get("route", "?")
        if faith > 0:
            colour = "green" if faith >= 0.7 else "orange"
            st.caption(
                f"Faithfulness: :{colour}[{faith:.2f}] &nbsp;|&nbsp; "
                f"Route: `{route}` &nbsp;|&nbsp; "
                f"Sources: {', '.join(sources) if sources else 'N/A'}"
            )

    st.session_state.messages.append({"role": "assistant", "content": answer})
