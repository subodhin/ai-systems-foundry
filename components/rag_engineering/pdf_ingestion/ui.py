
import streamlit as st

from components.rag_engineering.pdf_ingestion.extractor import PDFExtractor
from components.rag_engineering.text_cleaning.cleaner import TextCleaner


def render_pdf_ingestion_lab():

    st.header("📄 PDF Ingestion Lab")

    st.write(
        "Upload a CV or Job Description PDF "
        "to extract and inspect its content."
    )

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file is None:
        st.info("Upload a PDF to begin.")
        return

    file_bytes = uploaded_file.getvalue()

    extractor = PDFExtractor()
    cleaner = TextCleaner()

    try:
        # 1. Extract document metadata
        metadata = extractor.get_metadata(file_bytes)

        # 2. Extract text page by page
        pages = extractor.extract_pages(file_bytes)

        full_text = "\n\n".join(
            page.get("text", "") for page in pages
        )

        # 3. Clean extracted text page by page
        cleaned_pages = [
            {
                "page_number": page["page_number"],
                "text": cleaner.clean(page.get("text", ""))
            }
            for page in pages
        ]

        cleaned_text = "\n\n".join(
            page["text"] for page in cleaned_pages
        )

        # 4. Display document information
        st.success("PDF processed successfully!")

        native_count = sum(
            str(page.get("extraction_method", "")).lower() == "native"
            for page in pages
        )
        ocr_count = sum(
            str(page.get("extraction_method", "")).lower() == "ocr"
            for page in pages
        )
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        summary_col1.metric("Total Pages", metadata.get("page_count", len(pages)))
        summary_col2.metric("Native Extraction Pages", native_count)
        summary_col3.metric("OCR Extraction Pages", ocr_count)

        col1, col2, col3 = st.columns(3)

        col1.metric("Pages", metadata["page_count"])
        col2.metric("Original Characters", len(full_text))
        col3.metric(
            "Non-empty Pages",
            sum(bool(page["text"].strip()) for page in pages)
        )
        # 5. Display metadata
        with st.expander("Document Metadata"):
            st.json(metadata)

        # 6. Display original extracted content
        st.subheader("Extracted Content")

        for index, page in enumerate(pages, start=1):
            page_number = page.get("page_number", index)
            page_text = page.get("text", "")
            extraction_method = str(page.get("extraction_method", "")).lower()
            if extraction_method == "native":
                method_badge = "🟢 Native — PyMuPDF"
            elif extraction_method == "ocr":
                method_badge = "🟠 OCR — Tesseract"
            else:
                method_badge = "⚪ Extraction method unavailable"

            with st.expander(f"Page {page_number}"):
                st.markdown(f"**{method_badge}**")
                st.caption(f"Character count: {len(page_text)}")

                st.text_area(
                    "Extracted Text",
                    value=page_text,
                    height=200,
                    key=f"original_page_{page_number}"
                )

        # 7. Display cleaned content
        st.subheader("Text Cleaning")

        col1, col2 = st.columns(2)

        col1.metric("Original Characters", len(full_text))
        col2.metric("Cleaned Characters", len(cleaned_text))

        with st.expander("View Cleaned Text"):

            st.text_area(
                "Cleaned Content",
                value=cleaned_text,
                height=400
            )

        # 8. Download extracted text
        st.download_button(
            label="Download Extracted Text",
            data=full_text,
            file_name="extracted_document.txt",
            mime="text/plain"
        )

        # 9. Download cleaned text
        st.download_button(
            label="Download Cleaned Text",
            data=cleaned_text,
            file_name="cleaned_document.txt",
            mime="text/plain"
        )

    except Exception as exc:
        st.error(f"PDF processing failed: {exc}")
