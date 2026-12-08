
import streamlit as st

from components.rag_engineering.pdf_ingestion.extractor import PDFExtractor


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

    try:
        # Extract document information
        metadata = extractor.get_metadata(file_bytes)

        # Extract text page by page
        pages = extractor.extract_pages(file_bytes)

        full_text = "\n\n".join(
            page["text"] for page in pages
        )

        # Display document information
        st.success("PDF processed successfully!")

        col1, col2, col3 = st.columns(3)

        col1.metric("Pages", metadata["page_count"])
        col2.metric("Characters", len(full_text))
        col3.metric(
            "Non-empty Pages",
            sum(bool(page["text"].strip()) for page in pages)
        )

        # Display metadata
        with st.expander("Document Metadata"):
            st.json(metadata)

        # Display extracted text
        st.subheader("Extracted Content")

        for page in pages:

            with st.expander(f"Page {page['page_number']}"):

                st.text_area(
                    "Extracted Text",
                    value=page["text"],
                    height=200,
                    key=f"pdf_page_{page['page_number']}"
                )

        # Download extracted text
        st.download_button(
            label="Download Extracted Text",
            data=full_text,
            file_name="extracted_document.txt",
            mime="text/plain"
        )

    except Exception as exc:
        st.error(f"PDF processing failed: {exc}")
