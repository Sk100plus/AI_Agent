from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy 

load_dotenv()  # Load environment variables from .env file
client = OpenAI(
    base_url=os.getenv("BASE_URL"), 
    api_key=os.getenv("API_KEY")
)

def get_embedding(text):
    response = client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=text
    )
    return response.data[0].embedding

def cosine_similarity(vec1, vec2):
    dot_prod=numpy.dot(vec1, vec2)
    norm_vec1=numpy.linalg.norm(vec1)    
    norm_vec2=numpy.linalg.norm(vec2)   
    return dot_prod / (norm_vec1 * norm_vec2)


text1= "python is a programming language"
text2 ="python is use to build web application"
text3 ="I love eating pizza"

embedding1=get_embedding(text1)
embedding2=get_embedding(text2)
embedding3=get_embedding(text3)


similarity1=cosine_similarity(embedding1, embedding2)
similarity2=cosine_similarity(embedding1, embedding3)
similarity3=cosine_similarity(embedding2, embedding3)

print(f"Similarity between text1 and text2: {similarity1}")
print(f"Similarity between text1 and text3: {similarity2}")
print(f"Similarity between text2 and text3: {similarity3}")
