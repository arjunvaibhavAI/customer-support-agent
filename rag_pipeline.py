from langchain.vectorstores import FAISS
from langchain.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")


def load_docs():
    docs = []
    data_dir = "data"
    for file in os.listdir(data_dir):
        loader = TextLoader(os.path.join(data_dir, file))
        docs.extend(loader.load())
    return docs

def build_vectorstore(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    texts = splitter.split_documents(docs)
    embeddings = OllamaEmbeddings(model="tinyllama")
    return FAISS.from_documents(texts, embeddings)

def get_qa_chain(vectorstore):
    llm = ChatGroq(temperature=0, model_name="llama-3.3-70b-versatile")
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3 })
    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
