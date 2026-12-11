
from pathlib import Path
import hashlib
import uuid

import chromadb
import ollama
from pypdf import PdfReader


# ==========================================
# CONFIGURATION
# ==========================================

DOCS_FOLDER = Path("banking_docs")
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "banking_knowledge"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
BATCH_SIZE = 32


# ==========================================
# CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# READ PDF AND TXT DOCUMENTS
# ==========================================

def read_document(file_path):

    if file_path.suffix.lower() == ".pdf":

        reader = PdfReader(str(file_path))

        pages = []

        for page in reader.pages:
            pages.append(page.extract_text() or "")

        return "\n".join(pages)

    elif file_path.suffix.lower() == ".txt":

        return file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    return ""


# ==========================================
# SPLIT DOCUMENT INTO CHUNKS
# ==========================================

def split_text(text):

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ==========================================
# CHECK DOCUMENT CHANGES
# ==========================================

def get_file_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def document_needs_update(file_name, file_hash):

    old_records = collection.get(
        where={"source": file_name},
        include=["metadatas"]
    )

    old_metadatas = old_records.get("metadatas") or []

    if not old_metadatas:
        return True

    # Skip if all existing chunks have the same hash
    return not all(
        metadata.get("file_hash") == file_hash
        for metadata in old_metadatas
    )


# ==========================================
# PROCESS DOCUMENTS
# ==========================================

def process_documents():

    if not DOCS_FOLDER.exists():

        print("Error: banking_docs folder not found.")
        return

    files = sorted(
        file for file in DOCS_FOLDER.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".txt", ".pdf"]
    )

    if not files:

        print("No PDF or TXT documents found.")
        return

    total_chunks = 0
    skipped_files = 0

    print("\nStarting document processing...")

    for file_path in files:

        print(f"\nProcessing: {file_path.name}")

        try:

            text = read_document(file_path)

            if not text.strip():

                print("No readable text found. Skipping.")
                continue

            file_hash = get_file_hash(text)

            # Check whether document has changed
            if not document_needs_update(
                file_path.name,
                file_hash
            ):

                print("Document unchanged. Skipping.")
                skipped_files += 1
                continue

            # Remove old chunks before indexing updated file
            old_records = collection.get(
                where={"source": file_path.name}
            )

            if old_records["ids"]:

                collection.delete(
                    ids=old_records["ids"]
                )

            chunks = split_text(text)

            if not chunks:

                print("No readable text chunks found.")
                continue

            # Generate embeddings in batches
            for start in range(0, len(chunks), BATCH_SIZE):

                batch = chunks[start:start + BATCH_SIZE]

                response = ollama.embed(
                    model="nomic-embed-text",
                    input=batch
                )

                embeddings = response["embeddings"]

                ids = [
                    str(uuid.uuid4())
                    for _ in batch
                ]

                metadatas = [
                    {
                        "source": file_path.name,
                        "chunk": start + j,
                        "file_hash": file_hash
                    }
                    for j in range(len(batch))
                ]

                collection.add(
                    ids=ids,
                    documents=batch,
                    embeddings=embeddings,
                    metadatas=metadatas
                )

            print(f"Successfully indexed {len(chunks)} chunks.")

            total_chunks += len(chunks)

        except Exception as error:

            print(f"Error processing {file_path.name}: {error}")

    print("\n==========================================")
    print("DOCUMENT PROCESSING COMPLETED")
    print("==========================================")

    print("New chunks indexed:", total_chunks)
    print("Unchanged documents skipped:", skipped_files)
    print("Total documents found:", len(files))


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    process_documents()
