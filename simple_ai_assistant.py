
from openai import OpenAI
from dotenv import load_dotenv  
import os
from tools import TOOLS,run_tool
from Utilities.utilities import log  
from types import SimpleNamespace

load_dotenv()  # Load environment variables from .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)
messages=[]

MAX_STEPS=10
#bind behaviour how it will respond ?

messages.append({
    "role": "system",
    "content": """Remember: I am designing our AI agent for the company where I work, e.g., Zorvex Technologies.

You are a helpful, humble assistant for Zorvex Technologies employees.

Answer general questions (programming, science, advice) from your own knowledge.

Use get_current_time, get_city_weather, and get_user_city only for the current time, the weather, or the user's city.

For ANY question about Zorvex policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports, or travel expenses, you MUST first call search_knowledge_base.

Answer company questions ONLY from the text that search_knowledge_base returns.

Do not use outside knowledge for company facts.

After the answer, cite the source like (leave_policy.txt #3).

If the returned text does not contain the answer, say exactly:
"I could not find this in the knowledge base."

Keep answers under 100 words."""
})




def stream_chat(history):
    stream = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=history,
        tools=TOOLS,
        stream=True
    )

    calls = {}  # index -> tool call being built
    full_response=""
    label_printed=False


    try:
        for chunk in stream:
            if not chunk.choices:
                continue  # some servers send chunks with no choices

            delta = chunk.choices[0].delta

            # Content streaming =Do we have content from the model? If so, print it out and add to our full response
            if delta.content:
                if not label_printed:
                    print("Assistant: ", end="", flush=True)
                    label_printed=True
                print(delta.content, end="", flush=True)
                full_response+=delta.content

            # Tool call streaming = Do we have any tool calls from the model? If so, build them up in our calls dictionary

            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(
                        id=None,
                        function=SimpleNamespace(name="", arguments="")
                    ),
                )

                if tc.id:
                    obj.id = tc.id

                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name

                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments
    
    except KeyboardInterrupt:
        print("\nStreaming interrupted by user.")
        calls={}

    if label_printed:
        print()
        
    calls_list = []

    for key in sorted(calls):
        calls_list.append(calls[key])

    return full_response,calls_list

# CONVERT OUR COLLECTED TOOL CALLS INTO DICTIONARY FORMAT THAT THE api EXPECTS INSIDE AND ASSISTANT MESSAGE
def build_tool_calls_payload(tool_calls):
    payload = []
    for tool_call in tool_calls:
        payload.append({
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments
            }
        })
    return payload







while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the chat. Goodbye!")
        break
    messages.append({"role": "user", "content": user_input})

   
    for step in range(MAX_STEPS):
        full_response, tool_calls=stream_chat(messages)
        # msg=response.choices[0].message

        if not tool_calls:
            break

        log(f"Step {step+1}: model requested {len(tool_calls)} tool calls.")
       
        messages.append({
            "role": "assistant",
            "content": full_response,
            "tool_calls": build_tool_calls_payload(tool_calls)
        })

        for tool_call in tool_calls:
            result=run_tool(tool_call)
            messages.append({
                "role": "tool",
                "tool_id":tool_call.id,
                "content": str(result),
            })
    else:
        # it will run if for loop completely done
        fallback="Sorry, I could not finish within step limits"
        messages.append({
            "role":"assistant",
            "content":fallback
        })
        print("Assistant: "+fallback)
        continue
        

    




# response = client.chat.completions.create(
#     model=os.getenv("MODEL"),
#     messages=[
#         {"role": "user", "content": "Hello, how are you?"}
#     ]
# )

# print(response.choices[0].message.content)
