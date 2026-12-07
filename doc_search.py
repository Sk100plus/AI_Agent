
import os
from openai import OpenAI
from dotenv import load_dotenv
import numpy
load_dotenv()  # Load environment variables from .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)


EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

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





#add embediing in documents 


def add_embeddings(documents):
    for doc in documents:
        embedding = get_embedding(doc["text"])
        doc["vector"] = embedding
    return documents



#Search for the most relevant document based on cosine similarity
def search_documents(query, documents, TOP_K=3):
    query_vector = get_embedding(query)
    results=[]
    for document in documents:
        score=cosine_similarity(query_vector, document["vector"])
        results.append({"score": float(score), "source": document["source"], "text": document["text"], "size":len(document["text"])})
    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:TOP_K]





#testing method


def test(user_query, documents,top_k=3):
    print(f"\nUser Query: {user_query}\n")

    results = search_documents(user_query, documents, TOP_K=top_k)
    for r in results:
        print(f"Score: {r['score']:.4f}, Source: {r['source']}, Size: {r['size']}")
        print(f"Text: {r['text']}\n")



#LETS START TESTING 

documents=load_documents()
documents=add_embeddings(documents)

print(f"Loaded {len(documents)} documents with embeddings.\n")


user_query  = "What is the capital of France?"
test(user_query, documents, top_k=3)