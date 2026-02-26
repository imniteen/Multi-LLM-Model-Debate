"""
File processing module for LLM Council
Handles document upload, validation, and text extraction
"""

import os
from pathlib import Path
from typing import Tuple, Optional

# Supported file extensions
SUPPORTED_EXTENSIONS = {'.txt', '.pdf', '.docx'}

# Maximum file size: 5 MB
MAX_FILE_SIZE = 5 * 1024 * 1024

# Maximum content length (~12k tokens safety limit)
MAX_CONTENT_LENGTH = 50000


class FileProcessingError(Exception):
    """Custom exception for file processing errors."""
    pass


def validate_file(file_path: str, file_size: Optional[int] = None) -> Tuple[bool, str]:
    """
    Validate uploaded file for type and size constraints.

    Args:
        file_path: Path to the uploaded file
        file_size: Optional pre-computed file size

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not file_path:
        return False, "No file provided"

    # Check file extension
    ext = Path(file_path).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return False, f"Unsupported file type '{ext}'. Supported types: TXT, PDF, DOCX"

    # Check file size
    if file_size is None:
        try:
            file_size = os.path.getsize(file_path)
        except OSError as e:
            return False, f"Cannot read file: {str(e)}"

    if file_size > MAX_FILE_SIZE:
        size_mb = file_size / (1024 * 1024)
        return False, f"File too large ({size_mb:.1f} MB). Maximum size is 5 MB"

    if file_size == 0:
        return False, "File is empty"

    return True, ""


def extract_text_from_txt(file_path: str) -> str:
    """
    Extract text from a plain text file.

    Args:
        file_path: Path to the TXT file

    Returns:
        Extracted text content
    """
    encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']

    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue

    raise FileProcessingError("Could not decode text file. Please ensure it uses UTF-8 encoding.")


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file.

    Args:
        file_path: Path to the PDF file

    Returns:
        Extracted text content
    """
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        raise FileProcessingError("PyPDF2 library not installed. Run: pip install PyPDF2")

    try:
        reader = PdfReader(file_path)
        text_parts = []

        for page_num, page in enumerate(reader.pages, 1):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"[Page {page_num}]\n{page_text}")

        if not text_parts:
            raise FileProcessingError("PDF appears to contain no extractable text (may be scanned/image-based)")

        return "\n\n".join(text_parts)

    except FileProcessingError:
        raise
    except Exception as e:
        raise FileProcessingError(f"Failed to read PDF: {str(e)}")


def extract_text_from_docx(file_path: str) -> str:
    """
    Extract text from a DOCX file.

    Args:
        file_path: Path to the DOCX file

    Returns:
        Extracted text content
    """
    try:
        from docx import Document
    except ImportError:
        raise FileProcessingError("python-docx library not installed. Run: pip install python-docx")

    try:
        doc = Document(file_path)
        paragraphs = []

        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)

        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    if cell.text.strip():
                        row_text.append(cell.text.strip())
                if row_text:
                    paragraphs.append(" | ".join(row_text))

        if not paragraphs:
            raise FileProcessingError("DOCX document appears to be empty")

        return "\n\n".join(paragraphs)

    except FileProcessingError:
        raise
    except Exception as e:
        raise FileProcessingError(f"Failed to read DOCX: {str(e)}")


def truncate_content(text: str, max_length: int = MAX_CONTENT_LENGTH) -> Tuple[str, bool]:
    """
    Truncate text content if it exceeds maximum length.

    Args:
        text: Text content to potentially truncate
        max_length: Maximum allowed length

    Returns:
        Tuple of (truncated_text, was_truncated)
    """
    if len(text) <= max_length:
        return text, False

    # Find a good break point (end of sentence or paragraph)
    truncated = text[:max_length]

    # Try to break at paragraph
    last_para = truncated.rfind('\n\n')
    if last_para > max_length * 0.8:
        truncated = truncated[:last_para]
    else:
        # Try to break at sentence
        for punct in ['. ', '.\n', '! ', '!\n', '? ', '?\n']:
            last_sentence = truncated.rfind(punct)
            if last_sentence > max_length * 0.8:
                truncated = truncated[:last_sentence + 1]
                break

    return truncated, True


def process_uploaded_file(file_obj) -> Tuple[str, str, Optional[str]]:
    """
    Process an uploaded file and extract its text content.

    Args:
        file_obj: Gradio file object (has 'name' attribute with path)

    Returns:
        Tuple of (content, filename, error_message)
        If successful: (content, filename, None)
        If failed: ("", filename, error_message)
    """
    if file_obj is None:
        return "", "", None

    # Get file path from Gradio file object
    file_path = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)
    filename = Path(file_path).name

    # Validate file
    is_valid, error_msg = validate_file(file_path)
    if not is_valid:
        return "", filename, error_msg

    # Extract text based on file type
    ext = Path(file_path).suffix.lower()

    try:
        if ext == '.txt':
            content = extract_text_from_txt(file_path)
        elif ext == '.pdf':
            content = extract_text_from_pdf(file_path)
        elif ext == '.docx':
            content = extract_text_from_docx(file_path)
        else:
            return "", filename, f"Unsupported file type: {ext}"

        # Truncate if necessary
        content, was_truncated = truncate_content(content)

        if was_truncated:
            content += "\n\n[NOTE: Document was truncated due to length. Only the first portion is included.]"

        return content, filename, None

    except FileProcessingError as e:
        return "", filename, str(e)
    except Exception as e:
        return "", filename, f"Unexpected error processing file: {str(e)}"


def get_file_info(file_obj) -> Optional[str]:
    """
    Get a brief description of the uploaded file for display.

    Args:
        file_obj: Gradio file object

    Returns:
        File info string or None if no file
    """
    if file_obj is None:
        return None

    file_path = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)
    filename = Path(file_path).name

    try:
        file_size = os.path.getsize(file_path)
        if file_size < 1024:
            size_str = f"{file_size} B"
        elif file_size < 1024 * 1024:
            size_str = f"{file_size / 1024:.1f} KB"
        else:
            size_str = f"{file_size / (1024 * 1024):.1f} MB"

        return f"{filename} ({size_str})"
    except:
        return filename
