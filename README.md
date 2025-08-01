# E-Commerce Support Agent: Personalized AI Customer Assistant

This project is an AI-powered customer support assistant for e-commerce platforms that:

- Answers customer queries using a high-speed Groq LLM
- Uses RAG (Retrieval-Augmented Generation) over internal FAQs and policies
- Generates personalized support responses using company documents

---

## Features

- Ask free-form customer support questions
- AI retrieves relevant information from:
  - FAQs
  - Return policy
  - Shipping policy
- Get a step-by-step personalized support guide
- Built with Streamlit, Langchain, Groq, FAISS

---

## Tech Stack

- **Python + LangChain** for orchestration
- **Streamlit** for UI
- **FAISS** for local vector store
- **Groq** (llama-3.3-70b-versatile LLM) for response generation
- **Ollama** (TinyLlama) for embedding documents

---

## Installation

```bash
git clone https://github.com/yourusername/customer-support-agent.git
cd customer-support-agent
pip install -r requirements.txt
cp .env.template .env  # or manually create a .env with your GROQ_API_KEY
ollama run tinyllama
streamlit run app.py
