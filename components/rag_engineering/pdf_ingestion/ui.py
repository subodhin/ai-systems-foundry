import hashlib
import time

import streamlit as st

from components.rag_engineering.chunking import TextChunker
from components.rag_engineering.pdf_ingestion.extractor import PDFExtractor
from components.rag_engineering.text_cleaning.cleaner import TextCleaner


@st.cache_data(show_spinner="Extracting and cleaning PDF pages...")
def _process_pdf(file_bytes):
    """Cache extraction and cleaning so chunk settings can be explored quickly."""
    extractor = PDFExtractor()
    metadata = extractor.get_metadata(file_bytes)
    pages = extractor.extract_pages(file_bytes)
    cleaner = TextCleaner()
    cleaned_pages = [
        {
            "page_number": page.get("page_number", index),
            "extraction_method": page.get("extraction_method", "unknown"),
            "text": cleaner.clean(page.get("text", "")),
        }
        for index, page in enumerate(pages, start=1)
    ]
    return metadata, pages, cleaned_pages


def _coverage(chunks, pages):
    """Return the fraction of source characters covered by chunk ranges."""
    total_chars = sum(len(page["text"]) for page in pages)
    if total_chars == 0:
        return 100.0

    covered_chars = 0
    for page in pages:
        page_number = page["page_number"]
        intervals = sorted(
            (chunk["start_char"], chunk["end_char"])
            for chunk in chunks if chunk["page_number"] == page_number
        )
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        covered_chars += sum(end - start for start, end in merged)
    return 100.0 * covered_chars / total_chars


def _render_chunking_lab(pages, document_id):
    st.subheader("Interactive Chunking Lab")
    st.write(
        "Chunk size sets the maximum number of characters in a chunk. "
        "Overlap repeats a tail of one chunk at the start of the next so "
        "nearby context can travel together into retrieval."
    )
    st.caption(
        "Chunking matters because retrieval searches smaller, focused passages. "
        "Smaller chunks can improve focus but may split useful context; larger "
        "chunks retain context but can make matches less precise. Overlap can "
        "preserve context across boundaries, while increasing storage and the "
        "chance that retrieval returns duplicate context."
    )

    with st.form("chunking_configuration"):
        size_col, overlap_col = st.columns(2)
        chunk_size = size_col.number_input(
            "Chunk size (characters)", min_value=1, max_value=100000,
            value=1000, step=100, key="chunk_size_control",
        )
        if st.session_state.get("chunk_overlap_control", 150) >= int(chunk_size):
            st.session_state["chunk_overlap_control"] = int(chunk_size) - 1
        chunk_overlap = overlap_col.number_input(
            "Chunk overlap (characters)", min_value=0,
            max_value=int(chunk_size) - 1, value=min(150, int(chunk_size) - 1), step=25,
            key="chunk_overlap_control",
        )
        generate = st.form_submit_button("Generate chunks", type="primary")

    if generate:
        try:
            chunker = TextChunker(int(chunk_size), int(chunk_overlap))
            started = time.perf_counter()
            chunks = chunker.chunk_pages(pages, document_id)
            elapsed = time.perf_counter() - started
            st.session_state["rag_chunking_result"] = {
                "document_id": document_id,
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
                "chunks": chunks,
                "elapsed": elapsed,
            }
        except (TypeError, ValueError) as exc:
            st.error(str(exc))

    result = st.session_state.get("rag_chunking_result")
    if not result or result["document_id"] != document_id:
        st.info("Choose chunk settings and generate chunks to inspect the results.")
        return

    chunks = result["chunks"]
    sizes = [len(chunk["text"]) for chunk in chunks]
    coverage = _coverage(chunks, pages)
    average_size = sum(sizes) / len(sizes) if sizes else 0
    st.caption(
        f"Generated with chunk size {result['chunk_size']} and overlap "
        f"{result['chunk_overlap']} characters."
    )
    metrics = st.columns(7)
    metrics[0].metric("Total pages", len(pages))
    metrics[1].metric("Total chunks", len(chunks))
    metrics[2].metric("Average chunk size", f"{average_size:.1f} chars")
    metrics[3].metric("Minimum chunk size", f"{min(sizes) if sizes else 0} chars")
    metrics[4].metric("Maximum chunk size", f"{max(sizes) if sizes else 0} chars")
    metrics[5].metric("Overlap", f"{result['chunk_overlap']} chars")
    metrics[6].metric("Coverage", f"{coverage:.1f}%")
    st.caption(f"Chunking processing time: {result['elapsed']:.6f} seconds")

    if abs(coverage - 100.0) < 1e-9:
        st.success("Coverage validation passed: every source character is represented.")
    else:
        st.error(f"Coverage validation failed: {coverage:.2f}% of source characters are covered.")

    st.markdown("#### Chunk distribution by page")
    page_counts = [sum(chunk["page_number"] == page["page_number"] for chunk in chunks) for page in pages]
    st.bar_chart({"Page": [page["page_number"] for page in pages], "Chunks": page_counts}, x="Page", y="Chunks")
    st.markdown("#### Chunk size distribution")
    st.bar_chart({"Chunk": list(range(len(sizes))), "Characters": sizes}, x="Chunk", y="Characters")

    st.markdown("#### Original page text and generated chunks")
    chunks_by_page = {}
    for chunk in chunks:
        chunks_by_page.setdefault(chunk["page_number"], []).append(chunk)
    for page in pages:
        page_number = page["page_number"]
        page_chunks = chunks_by_page.get(page_number, [])
        with st.expander(f"Page {page_number}: {len(page_chunks)} chunks"):
            original_col, chunks_col = st.columns(2)
            original_col.text_area(
                "Cleaned page text", page["text"], height=250,
                key=f"chunk_original_{document_id}_{page_number}",
            )
            for chunk in page_chunks:
                with chunks_col.container(border=True):
                    st.markdown(
                        f"**Chunk {chunk['chunk_index']}** · "
                        f"{len(chunk['text'])} characters"
                    )
                    st.caption(
                        f"Page: {chunk['page_number']} | "
                        f"Offsets: {chunk['start_char']}–{chunk['end_char']} | "
                        f"Method: {chunk['extraction_method']}"
                    )
                    st.json({key: value for key, value in chunk.items() if key != "text"})
                    st.text_area(
                        "Chunk text",
                        chunk["text"],
                        height=160,
                        key=f"chunk_text_{document_id}_{page_number}_{chunk['chunk_index']}",
                    )

def render_pdf_ingestion_lab():
    st.header("📄 PDF Ingestion and Chunking Lab")
    st.write("Upload a CV or Job Description PDF to extract, clean and chunk its content.")

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded_file is None:
        st.info("Upload a PDF to begin.")
        return

    file_bytes = uploaded_file.getvalue()
    document_id = hashlib.sha256(file_bytes).hexdigest()

    try:
        metadata, pages, cleaned_pages = _process_pdf(file_bytes)
        full_text = "\n\n".join(page.get("text", "") for page in pages)
        cleaned_text = "\n\n".join(page["text"] for page in cleaned_pages)

        st.success("PDF processed successfully!")
        native_count = sum(str(page.get("extraction_method", "")).lower() == "native" for page in pages)
        ocr_count = sum(str(page.get("extraction_method", "")).lower() == "ocr" for page in pages)
        ocr_failed_count = sum(str(page.get("extraction_method", "")).lower() == "ocr_failed" for page in pages)
        summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
        summary_col1.metric("Total Pages", metadata.get("page_count", len(pages)))
        summary_col2.metric("Native Extraction Pages", native_count)
        summary_col3.metric("OCR Extraction Pages", ocr_count)
        summary_col4.metric("OCR Pages Without Text", ocr_failed_count)

        col1, col2, col3 = st.columns(3)
        col1.metric("Pages", metadata.get("page_count", len(pages)))
        col2.metric("Original Characters", len(full_text))
        col3.metric("Non-empty Pages", sum(bool(page.get("text", "").strip()) for page in pages))
        with st.expander("Document Metadata"):
            st.json(metadata)

        st.subheader("Extracted Content")
        for index, page in enumerate(pages, start=1):
            page_number = page.get("page_number", index)
            page_text = page.get("text", "")
            method = str(page.get("extraction_method", "")).lower()
            method_badge = "🟢 Native — PyMuPDF" if method == "native" else (
                "🟠 OCR — Tesseract" if method == "ocr" else (
                    "🔴 OCR attempted; no text returned" if method == "ocr_failed"
                    else "⚪ Extraction method unavailable"
                )
            )
            with st.expander(f"Page {page_number}"):
                st.markdown(f"**{method_badge}**")
                st.caption(f"Character count: {len(page_text)}")
                st.text_area("Extracted Text", value=page_text, height=200, key=f"original_page_{page_number}")

        st.subheader("Text Cleaning")
        clean_col1, clean_col2 = st.columns(2)
        clean_col1.metric("Original Characters", len(full_text))
        clean_col2.metric("Cleaned Characters", len(cleaned_text))
        with st.expander("View Cleaned Text"):
            st.text_area("Cleaned Content", value=cleaned_text, height=400)

        st.download_button("Download Extracted Text", full_text, "extracted_document.txt", "text/plain")
        st.download_button("Download Cleaned Text", cleaned_text, "cleaned_document.txt", "text/plain")

        _render_chunking_lab(cleaned_pages, document_id)
    except Exception as exc:
        st.error(f"PDF processing failed: {exc}")
