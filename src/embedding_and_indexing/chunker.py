from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

def chunker(df):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 100,
        chunk_overlap = 20,
        separators = ["\n\n", "\n", " ", ""],
        length_function = len
    )

    documents = []

    for i, row in df.iterrows():
        complaint = row["Consumer complaint narrative"]
        chunks = splitter.split_text(complaint)

        for chunk in chunks:
            documents.append(Document(page_content = chunk, 
                                      metadata = {"complaint_id": row["Complaint ID"],
                                                "product": row["Product"],
                                                "issue": row["Issue"]}))

    for i in range(min(20, len(documents))):
        print(documents[i])
    
    return documents