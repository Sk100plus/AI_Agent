
import os
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS
from types import SimpleNamespace

load_dotenv()  # Load environment variables from .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[
        {
            "role": "user",
            "content": "Tell me weather of Pune and Delhi "
        }
    ],
    tools=TOOLS,
    stream=True
)



calls = {}  # index -> tool call being built

for chunk in stream:
    if not chunk.choices:
        continue  # some servers send chunks with no choices

    delta = chunk.choices[0].delta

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

calls_list = []

for key in sorted(calls):
    calls_list.append(calls[key])
