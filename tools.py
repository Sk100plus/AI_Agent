from datetime import datetime
import requests
import json
from Utilities.utilities import log
from rag import search
def get_current_time():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def get_city_weather(city):
    url=f"https://wttr.in/{city}?format=3"
    res=requests.get(url)
    res.raise_for_status()  # Raise an exception for HTTP errors
    return res.text

def get_user_city():
    return "Bangalore"




def search_knowledge_base(query):
    results=search(query,top_k=3)
    log(f"Search results for query '{query}': {results}")
    for r in results:
        log(f"Score: {r['score']:.4f}, Source: {r['source']}, Size: {r['size']}")
        log(f"Text: {r['text']}\n")

    blocks=[]

    for r in results:
        sourcseFile=r['source']
        chunkId=r['chunk_id']
        chunkText=r['text']
        header=f"Source: {sourcseFile}, Chunk ID: {chunkId}, Size: {r['size']}"
        block=f"{header}\n{chunkText}"
        blocks.append(block)


    return "\n\n".join(blocks)





    

TOOLS=[
    {
     "type": "function",
     "function":{
            "name": "get_current_time",
            "description": "Get the current date and time in the format YYYY-MM-DD HH:MM:SS",
            "parameters": {"type": "object", "properties": {}},
     }
    },

    {
        "type": "function",
        "function":{
            "name": "get_city_weather",
            "description": "Get the current weather for a specified city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get the weather for."
                    },
                },
                "required": ["city"]
            },
        }
    },
    {
        "type":"function",
        "function":{
            "name":"search_knowledge_base",
            "description":"Search for relevant information in the knowledge base.",
            "parameters":{
                "type":"object",
                "properties":{
                    "query":{
                        "type":"string",
                        "description":"The query to search in the knowledge base."
                    }
                },
                "required":["query"]
            }
        }
    }

]


FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_city_weather": get_city_weather,
    "get_user_city": get_user_city,
    "search_knowledge_base": search_knowledge_base
}



def run_tool(tool_call):
     func_name=tool_call.function.name
     func_args={}
     try:
        func_args=json.loads(tool_call.function.arguments or "{}")
        log(f"Calling tool {func_name} with arguments: {func_args}")
        fn=FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result=fn(**func_args)
     except Exception as e:
        result=f"Error while running {func_name}:{e}"
    
     log(f"Tool {func_name} returned: {result}")
     return str(result)


