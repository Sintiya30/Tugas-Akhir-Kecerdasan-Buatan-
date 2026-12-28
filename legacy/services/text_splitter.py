from langchain_text_splitters import RecursiveCharacterTextSplitter


def make_chunks(documents, settings):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings["size"], chunk_overlap=settings["overlap"],
    )
    chunks = []
    for doc in sorted(documents, key=lambda item: item["id"]):
        for section, (page, text) in enumerate(doc["sections"]):
            for number, part in enumerate(splitter.split_text(text), start=1):
                chunks.append({
                    "id": f'{doc["id"]}:{section + 1}:{number}',
                    "document_id": doc["id"], "name": doc["name"], "page": page, "text": part,
                })
    return chunks

