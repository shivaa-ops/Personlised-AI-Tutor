import io
import os

import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import google.generativeai as genai

from config import DB_FAISS_PATH, GOOGLE_API_KEY, Presentation


@st.cache_resource(show_spinner=False)
def get_embeddings_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def guess_mime_type(file_name):
    lower = file_name.lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".jpg") or lower.endswith(".jpeg"):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    return "image/jpeg"


def extract_image_text_with_gemini(image_bytes, mime_type, source_name):
    if not GOOGLE_API_KEY:
        return ""

    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(
            [
                (
                    "Extract all readable text and explain the diagram/figure in this image. "
                    "If it looks like a handwritten note, transcribe carefully. "
                    "If it looks like a circuit/technical diagram, list components and key connections. "
                    f"Source name: {source_name}."
                ),
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": image_bytes,
                    }
                },
            ]
        )
        return (response.text or "").strip()
    except Exception:
        return ""


def get_pdf_items(pdf_docs):
    items = []
    for pdf in pdf_docs:
        pdf_name = getattr(pdf, "name", "uploaded.pdf")
        try:
            pdf_reader = PdfReader(pdf)
            for page_index, page in enumerate(pdf_reader.pages, start=1):
                content = page.extract_text() or ""
                if content.strip():
                    items.append(
                        {
                            "text": content,
                            "metadata": {
                                "source": pdf_name,
                                "source_type": "pdf",
                                "location": f"page {page_index}",
                            },
                        }
                    )
        except Exception:
            continue
    return items


def get_ppt_items(ppt_docs):
    items = []
    if Presentation is None:
        return items

    for ppt in ppt_docs:
        ppt_name = getattr(ppt, "name", "uploaded.pptx")
        try:
            presentation = Presentation(io.BytesIO(ppt.getvalue()))
        except Exception:
            continue

        for slide_index, slide in enumerate(presentation.slides, start=1):
            slide_text_parts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    slide_text_parts.append(shape.text)

                if hasattr(shape, "image") and GOOGLE_API_KEY:
                    try:
                        image_blob = shape.image.blob
                        image_mime = shape.image.content_type or "image/jpeg"
                        image_summary = extract_image_text_with_gemini(image_blob, image_mime, ppt_name)
                        if image_summary:
                            slide_text_parts.append(f"[Image Summary] {image_summary}")
                    except Exception:
                        pass

            merged_text = "\n".join(part.strip() for part in slide_text_parts if part and part.strip())
            if merged_text:
                items.append(
                    {
                        "text": merged_text,
                        "metadata": {
                            "source": ppt_name,
                            "source_type": "ppt",
                            "location": f"slide {slide_index}",
                        },
                    }
                )
    return items


def get_image_items(image_docs):
    items = []
    for image in image_docs:
        image_name = getattr(image, "name", "uploaded_image")
        image_bytes = image.getvalue()
        image_mime = guess_mime_type(image_name)

        extracted = extract_image_text_with_gemini(image_bytes, image_mime, image_name)
        if extracted:
            items.append(
                {
                    "text": extracted,
                    "metadata": {
                        "source": image_name,
                        "source_type": "image",
                        "location": "full image",
                    },
                }
            )
    return items


def get_training_items(uploaded_docs):
    pdf_docs = [file for file in uploaded_docs if file.name.lower().endswith(".pdf")]
    ppt_docs = [file for file in uploaded_docs if file.name.lower().endswith((".ppt", ".pptx"))]
    image_docs = [file for file in uploaded_docs if file.name.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]

    items = []
    items.extend(get_pdf_items(pdf_docs))
    items.extend(get_ppt_items(ppt_docs))
    items.extend(get_image_items(image_docs))
    return items


def get_text_chunks(training_items):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []
    for item in training_items:
        item_text = item.get("text", "")
        metadata = item.get("metadata", {})
        split_texts = text_splitter.split_text(item_text)
        for idx, piece in enumerate(split_texts, start=1):
            piece_clean = piece.strip()
            if not piece_clean:
                continue
            chunk_metadata = dict(metadata)
            chunk_metadata["chunk"] = idx
            chunks.append({"text": piece_clean, "metadata": chunk_metadata})
    return chunks


def train_and_save_model(text_chunks, index_path=DB_FAISS_PATH):
    embeddings = get_embeddings_model()
    chunk_texts = [item["text"] for item in text_chunks]
    chunk_metadatas = [item["metadata"] for item in text_chunks]

    vector_store = FAISS.from_texts(chunk_texts, embedding=embeddings, metadatas=chunk_metadatas)
    parent_dir = os.path.dirname(index_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    vector_store.save_local(index_path)
    load_vector_store_cached.clear()
    return vector_store


@st.cache_resource(show_spinner=False)
def load_vector_store_cached(index_path):
    embeddings = get_embeddings_model()
    return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
