import argparse
import os
import sys
import json

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
        tools = [{
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                        "type": "string",
                        "description": "The path to the file to read"
                        }
                    },
                    "required": ["file_path"]
                }
            }
        }],
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    # TODO: Uncomment the following line to pass the first stage
    
    # check if the model is asking to use the tool
    if chat.choices[0].message.tool_calls is not None and len(chat.choices[0].message.tool_calls) > 0:
        tool_call = chat.choices[0].message.tool_calls[0]
        # read the function name to determine which tool to call
        function_name = tool_call.function.name
        # read the function arguments
        function_arguments = tool_call.function.arguments
        if function_name == "Read":
            args_dict = json.loads(function_arguments)
            file_path = args_dict["file_path"]
            with open(file_path, "r") as f:
                file_contents = f.read()
            print(file_contents)
    else:
        print(chat.choices[0].message.content)

if __name__ == "__main__":
    main()
