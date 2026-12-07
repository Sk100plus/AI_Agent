
import os
from openai import OpenAI
from dotenv import load_dotenv
import numpy
load_dotenv()  # Load environment variables from .env file
import json
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)


EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")
# Get the embedding for a given text using the OpenAI API
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding



#get cosine similarity between two vectors

def cosine_similarity(vec1, vec2):
    dot_prod = numpy.dot(vec1, vec2)
    norm_vec1 = numpy.linalg.norm(vec1)    
    norm_vec2 = numpy.linalg.norm(vec2)   
    return dot_prod / (norm_vec1 * norm_vec2)




#load the documents from the knowledge base folder
def load_documents(folder=KB_FOLDER):
    documents = []
    for filename in sorted(os.listdir(folder)):
        if filename.endswith(".txt"):
            with open(os.path.join(folder, filename), "r", encoding="utf-8") as f:
                content = f.read()
                documents.append({"source": filename, "text": content})
    return documents





#add embediing in chunks 
def add_embeddings(chunks):
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["vector"] = vector

    return chunks



#Search for the most relevant chunk based on cosine similarity
def search_documents(query, chunks, TOP_K=3):
    query_vector = get_embedding(query)

    results=[]
    for chunk in chunks:
        score=cosine_similarity(query_vector, chunk["vector"])
        results.append({"score": float(score), "source": chunk["source"], "chunk_id":chunk["chunk_id"], "text": chunk["text"], "size":len(chunk["text"])})
    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:TOP_K]



#testing method


def test(user_query, chunks, top_k=3):
    print(f"\nUser Query: {user_query}\n")

    results = search_documents(user_query, chunks, TOP_K=top_k)

    for r in results:
        print(
            f"{r['score']:.2f} - {r['source']} - "
            f"{r['size']} characters"
        )


def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f,  indent=4)


def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


#Takes one file and create multiple chunks one section=one chunk
def chunk_document(document):
    chunks = []

    lines = document["text"].splitlines()

    chunk_size = 4

    for i in range(0, len(lines), chunk_size):
        part = "\n".join(lines[i:i + chunk_size]).strip()

        if part:
            chunks.append({
                "source": document["source"],
                "chunk_id": len(chunks),
                "text": part
            })

    return chunks


def create_chunks():
    documents = load_documents()
    chunks = []

    for doc in documents:
        chunks.extend(chunk_document(doc))


    return chunks

#LETS START TESTING 
chunks=[]


if os.path.exists(VECTOR_STORE_FILE):
    chunks=load_vector_store()
    print(f"Loaded {len(chunks)} chunks from vector store file {VECTOR_STORE_FILE}.\n")

else:
    chunks=create_chunks()
    chunks=add_embeddings(chunks)
    save_vector_store(chunks)
    print(f"Created and saved {len(chunks)} chunks to vector store file {VECTOR_STORE_FILE}")

print(f"Loaded {len(chunks)} chunks from our knowledge base .\n")


user_query  = "What are benefits of Maternity Leaves ?"
test(user_query, chunks, top_k=3)