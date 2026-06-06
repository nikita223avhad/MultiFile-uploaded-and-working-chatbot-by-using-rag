from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pandas as pd
import chromadb

from PIL import Image
import pytesseract


# Windows Tesseract Path
# Change if installed elsewhere
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_text_from_image(uploaded_file):
    """
    Extract text from image using OCR
    """

    image = Image.open(uploaded_file)

    text = pytesseract.image_to_string(image)

    return text


def get_vectordb(uploaded_files):

    text = ""

    # Read all uploaded files
    for uploaded_file in uploaded_files:

        # PDF
        if uploaded_file.name.endswith(".pdf"):

            pdf = PdfReader(uploaded_file)

            for page in pdf.pages:

                page_text = page.extract_text()

                if page_text:
                    text += page_text + "\n"

        # TXT
        elif uploaded_file.name.endswith(".txt"):

            text += uploaded_file.read().decode("utf-8") + "\n"

        # XLSX
        elif uploaded_file.name.endswith(".xlsx"):

            df = pd.read_excel(uploaded_file)

            text += df.to_string() + "\n"

        # IMAGE
        elif uploaded_file.name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            try:

                image_text = extract_text_from_image(
                    uploaded_file
                )

                text += (
                    f"\nIMAGE FILE: {uploaded_file.name}\n"
                    f"{image_text}\n"
                )

            except Exception as e:

                print(
                    f"Error processing image "
                    f"{uploaded_file.name}: {e}"
                )

    # Validation
    if not text.strip():

        raise ValueError(
            "No readable text found in uploaded files."
        )

    # Chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    if len(chunks) == 0:

        raise ValueError(
            "No chunks were created."
        )

    # Chroma DB
    client = chromadb.Client()

    collection = client.get_or_create_collection(
        name="documents_collection"
    )

    # Clear old records
    try:

        existing = collection.get()

        if existing["ids"]:

            collection.delete(
                ids=existing["ids"]
            )

    except Exception:
        pass

    # Store chunks
    collection.add(
        ids=[
            f"id_{i}"
            for i in range(len(chunks))
        ],
        documents=chunks
    )

    return collection