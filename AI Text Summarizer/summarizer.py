import streamlit as st
from transformers import pipeline

# Load model once and cache it (for faster performance)
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

summarizer = load_summarizer()

# Streamlit UI
st.title("📝 AI Text Summarizer")
st.write("Paste your long text below and click Summarize. This app uses HuggingFace Transformers for free!")

# Input box
input_text = st.text_area("Enter text here:", height=200)

# Button
if st.button("Summarize"):
    if len(input_text.strip()) > 0:
        summary = summarizer(input_text, max_length=100, min_length=30, do_sample=False)
        st.subheader("Summary")
        st.success(summary[0]['summary_text'])
    else:
        st.warning("Please enter some text to summarize.")
