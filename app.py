import streamlit as st
from rag_pipeline import load_docs, build_vectorstore, get_qa_chain

st.set_page_config(page_title="E-Commerce Support Assistant", layout="centered")
st.title("E-Commerce Support Assistant")
st.markdown("Ask any question about our return, shipping or order policies.")

# Load RAG pipeline (cache to avoid reload).

@st.cache_resource
def init_pipeline():
    docs = load_docs()
    vectordb = build_vectorstore(docs)
    return get_qa_chain(vectordb)

qa_chain = init_pipeline()

query = st.text_input("Ask your question:")
if query:
    with st.spinner("Thinking..."):
        response = qa_chain.run(query)
        st.markdown("Personalized Guide")
        st.markdown(response)
