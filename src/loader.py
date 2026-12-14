from pathlib import Path
from pypdf import PdfReader
def load_document(path:str)->str:
    suffix=Path(path).suffix.lower()
    if suffix==".txt":
        return Path(path).read_text(encoding="utf-8")

    if suffix==".pdf":
        from pypdf import PdfReader
        reader=PdfReader(path)
        return "\n".join([page.extract_text() or "" for page in reader.pages])

    if suffix==".docx":
        from docx import Document
        doc=Document(path)
        return "\n".join([para.text for para in doc.paragraphs])
   