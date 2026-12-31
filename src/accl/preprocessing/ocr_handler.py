"""OCR handler for PDF text extraction fallback."""
import fitz  # PyMuPDF
from pdf2image import convert_from_path
import pytesseract
import logging

logger = logging.getLogger("ACCL_Preprocess")

OCR_LANG_MAP = {
    "Chinese": "chi_sim+eng",
    "English": "eng",
}


def is_pdf_text_based(pdf_path: str) -> bool:
    """Check if the PDF contains selectable text."""
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text = page.get_text("text")
            if text.strip():
                doc.close()
                return True
        doc.close()
        return False
    except Exception as e:
        logger.error("Error checking PDF text type: %s", e)
        return False


def extract_text_with_ocr(pdf_path: str, language: str = "English") -> str | None:
    """Convert PDF pages to images and perform OCR."""
    ocr_lang = OCR_LANG_MAP.get(language, "eng")
    text_content = []

    try:
        images = convert_from_path(pdf_path, dpi=300)

        for i, image in enumerate(images):
            text = pytesseract.image_to_string(image, lang=ocr_lang)
            if text.strip():
                text_content.append(f"[Page {i + 1}]\n{text}")

        return "\n".join(text_content)
    except Exception as e:
        logger.error("OCR failed for %s: %s", pdf_path, e)
        return None

