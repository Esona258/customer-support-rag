import re

def clean_text(text: str) -> str:
    """
    Clean and normalize text before embedding or display.

    Why this function exists:
    - Customer support data often contains line breaks, extra spaces, or mixed formatting
    - Cleaning text makes embeddings more consistent
    - Consistent embeddings improve similarity search results

    This function is intentionally simple and readable.
    """

    # Handle missing or null values safely
    if text is None:
        return ""

    # Convert any input to string (just in case)
    text = str(text)

    # Replace line breaks with spaces so text is one continuous sentence
    text = text.replace("\r", " ").replace("\n", " ")

    # Replace multiple spaces with a single space
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text
