from sqlalchemy import Column, Integer, Text, DateTime, func
from sqlalchemy.orm import declarative_base
from pdf_loader import load_pdf
from chunker import split_documents
from vectore_store import get_vector_store

Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True)   # created by Postgres
    title = Column(Text, nullable=False)
    source = Column(Text)
    doc_type = Column(Text)
    chunk_count = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

def ingest_pdf(db, path, title):
    # 1. create the row and get the id
    doc = Document(title=title, source=path, doc_type="pdf")
    db.add(doc)
    db.flush()          # sends the INSERT, doc.id is now filled
    document_id = doc.id
    pages = load_pdf(path)
    chunks = split_documents(pages)

    # 3. tag every chunk with the id
    for c in chunks:
        c.metadata["document_id"] = document_id

    # 4. store in Chroma
    vector_store = get_vector_store()
    vector_store.add_documents(chunks)

    doc.chunk_count = len(chunks)
    db.commit()
    return document_id