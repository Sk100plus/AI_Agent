from openai import OpenAI

from dotenv import load_dotenv


import os

load_dotenv()  # Load environment variables from .env file
client = OpenAI(
    base_url=os.getenv("BASE_URL"), 
    api_key=os.getenv("API_KEY")
)


response=client.embeddings.create(
    model=os.getenv("EMBEDDING_MODEL"),
    input="The quick brown fox jumped over the lazy dog."
)

print(response.data[0].embedding)

for i,emb in enumerate(response.data):
    print(f"Dimension {i}: {emb}")