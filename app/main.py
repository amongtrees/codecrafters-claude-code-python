import argparse
import os
import sys
import json
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def execute_tool_call(tool_call):
    function_name = tool_call.function.name
    function_arguments = json.loads(tool_call.function.arguments)
    if function_name == "Read":
        file_path = function_arguments["file_path"]
        with open(file_path, "r") as f:
            file_contents = f.read()
        return file_contents
    elif function_name == "Write":
        file_path = function_arguments["file_path"]
        content = function_arguments["content"]
        with open(file_path, "w") as f:
            f.write(content)
        return f"Wrote to {file_path}: {content}"
    elif function_name == "Shell":
        command = function_arguments["command"]
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        return f"Command: {command}\nReturn code: {result.returncode}\nOutput: {result.stdout}\nError: {result.stderr}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "user", "content": args.p}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path to the file to read",
                        }
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "required": ["file_path", "content"],
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path of the file to write to",
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to write to the file",
                        },
                    },
                },
            },
        },
        # shell tool
        {
            "type": "function",
            "function": {
                "name": "Shell",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The command to execute",
                        }
                    },
                    "required": ["command"],
                },
            },
        }
    ]
    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools,
        )
        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": message.tool_calls,
            }
        )
        # print(f"Assistant: {message.content}")

        # You can use print statements as follows for debugging, they'll be visible when running tests.
        # print("Logs from your program will appear here!", file=sys.stderr)

        # check if the model is asking to use the tool
        if message.tool_calls is not None and len(message.tool_calls) > 0:
            tool_calls = message.tool_calls
            for tool_call in tool_calls:
                result = execute_tool_call(tool_call)
                messages.append(
                    {"role": "tool", "tool_call_id": tool_call.id, "content": result}
                )
        else:
            break
    print(chat.choices[0].message.content)


if __name__ == "__main__":
    main()
