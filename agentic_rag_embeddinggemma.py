import streamlit as st
import os
import time
from rag_pipeline.pipeline import process_pdf, add_data, chain
from rag_pipeline.utils import display_base64_image

# ✅ LangChain / OpenAI / Groq setup
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

st.set_page_config(page_title="Multi-modal RAG Q&A", layout="wide")
st.title("📄 Multi-modal RAG PDF Q&A")

# ---------------- Upload PDF ----------------
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
if uploaded_file:
    os.makedirs("uploads", exist_ok=True)
    file_path = f"uploads/{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())
    st.success("PDF uploaded successfully!")

    # ---------------- Extract PDF ----------------
    texts, tables, images = process_pdf(file_path)
    st.write(f"Extracted {len(texts)} text chunks, {len(tables)} tables, {len(images)} images.")

    # ---------------- Summarize Text ----------------
    st.info("Summarizing text...")
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")  # make sure key is set

    groq_model = ChatGroq(model="llama-3.1-8b-instant", temperature=0.5)
    prompt_text = """
    You are an assistant tasked with summarizing tables and text.
    Give a concise summary of the table or text.
    Respond only with the summary, no additional comment.
    Table or text chunk: {element}
    """
    prompt = ChatPromptTemplate.from_template(prompt_text)
    summarize_chain = {"element": lambda x: x} | prompt | groq_model | StrOutputParser()

    text_summaries = []
    for t in texts:
        try:
            summary = summarize_chain.invoke(t.text if hasattr(t, "text") else str(t))
            text_summaries.append(summary)
            time.sleep(1)
        except Exception as e:
            st.warning(f"Text summarization failed: {e}")
            text_summaries.append("")

    # ---------------- Summarize Tables ----------------
    table_summaries = []
    for table in tables:
        table_text = getattr(table.metadata, "text_as_html", "")
        try:
            summary = summarize_chain.invoke(table_text)
            table_summaries.append(summary)
            time.sleep(1)
        except Exception as e:
            st.warning(f"Table summarization failed: {e}")
            table_summaries.append("")

    # ---------------- Summarize Images ----------------
    st.info("Summarizing images...")
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
    image_model = ChatOpenAI(
        model="openai/gpt-4o-mini",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=0
    )

    image_summaries = []
    for img in images:
        prompt_template = f"""
        Describe the image in detail. 
        The image is part of a research paper explaining the topic.
        Be specific about charts, tables, or diagrams if present.
        """
        messages = [
            ("user", [
                {"type": "text", "text": prompt_template},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}} 
            ])
        ]
        prompt = ChatPromptTemplate.from_messages(messages)
        try:
            summary = (prompt | image_model | StrOutputParser()).invoke({"image": img})
            image_summaries.append(summary)
            time.sleep(1)
        except Exception as e:
            st.warning(f"Image summarization failed: {e}")
            image_summaries.append("")

    # ---------------- Add Data to Vectorstore ----------------
    add_data(texts, text_summaries, tables, table_summaries, images, image_summaries)
    st.success("PDF processed and vectorized!")

# ---------------- Ask Questions ----------------
query = st.text_input("Ask a question about the PDF:")
if query:
    with st.spinner("Generating answer..."):
        answer = chain.invoke(query)
        st.markdown(f"**Answer:** {answer}")

# ---------------- Display Images ----------------
if st.checkbox("Show extracted images") and uploaded_file:
    st.subheader("Extracted Images")
    for img in images:
        display_base64_image(img)
