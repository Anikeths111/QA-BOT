import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- Load Saved Models ----------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("saved_embedding_model")  # path to your saved embedding model

@st.cache_resource
def load_qa_model():
    tokenizer = AutoTokenizer.from_pretrained("saved_flan_t5_tokenizer")  # path to saved tokenizer
    qa_model = AutoModelForSeq2SeqLM.from_pretrained("saved_flan_t5_model")  # path to saved model
    return tokenizer, qa_model

@st.cache_data
def load_faiss_index():
    index = faiss.read_index("saved_faiss.index")  # path to saved FAISS index
    chunks = np.load("saved_chunks.npy", allow_pickle=True)  # path to saved chunks
    return index, chunks

# ---------------- Retrieve Relevant Chunks ----------------
def get_relevant_chunks(question, chunks, embeddings, index, top_k=5):
    question_vec = embeddings.encode([question], convert_to_numpy=True)
    distances, indices = index.search(question_vec, top_k)
    return [chunks[i] for i in indices[0]]

# ---------------- Generate Answer ----------------
def generate_answer_local(question, context, tokenizer, qa_model, max_length=200):
    input_text = f"Answer the question based on the context:\nContext: {context}\nQuestion: {question}\nAnswer:"
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True)
    outputs = qa_model.generate(**inputs, max_length=max_length)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ---------------- Streamlit App ----------------
st.title("PDF Q/A Bot 📄🤖")

# Load all models and index
with st.spinner("Loading models and index..."):
    embedding_model = load_embedding_model()
    tokenizer, qa_model = load_qa_model()
    index, chunks = load_faiss_index()
    st.success("Models and index loaded successfully ✅")

# Ask question
question = st.text_input("Ask a question:")
if st.button("Get Answer"):
    if question.strip() == "":
        st.warning("Please enter a question!")
    else:
        # Retrieve relevant chunks
        relevant_chunks = get_relevant_chunks(question, chunks, embedding_model, index)
        context = " ".join(relevant_chunks)
        
        # Generate answer
        answer = generate_answer_local(question, context, tokenizer, qa_model)
        st.success(answer)
