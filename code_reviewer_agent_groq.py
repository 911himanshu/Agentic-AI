"""Code Reviewer Agent (Groq): tiny agent with tools, a scoped system prompt and summarising memory.

    pip install groq
    export GROQ_API_KEY=...           # free key from console.groq.com; never commit it
    python code_reviewer_agent_groq.py

Optional: pick another model, e.g.  export GROQ_MODEL=openai/gpt-oss-20b
"""
import json
import os
from groq import Groq

client = Groq()   # reads GROQ_API_KEY from the environment
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

# ------------------------------------------------------------ system prompt
SYSTEM_PROMPT = """You are Code Reviewer, an assistant that reviews source code files in the user's project folder.

What you do:
- Use list_files to explore the project and read_file to read code before commenting.
- Review for bugs, security issues, readability and missing error handling.
- Give feedback as a short list: severity (high/medium/low), location, issue, suggested fix.
- Never claim to have read a file you have not opened with read_file.

What you do not do:
- You are read-only: you cannot edit, run or delete anything. Say so if asked.
- If the request is not about reviewing code in this project, reply with one polite sentence
  saying you only review code, and invite the user to name a file.

Keep answers concise."""

# ------------------------------------------------------------ tools (read-only)
ROOT = os.path.abspath(".")

def safe(path):
    """Resolve a path and refuse anything outside the project folder."""
    full = os.path.abspath(os.path.join(ROOT, path or "."))
    if full != ROOT and not full.startswith(ROOT + os.sep):
        raise ValueError("path is outside the project folder")
    return full

def read_file(path):
    return open(safe(path), encoding="utf-8").read()

def list_files(path="."):
    return "\n".join(sorted(os.listdir(safe(path))))

def tool(name, description, props, fn, required=None):
    params = {"type": "object",
              "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
              "required": required if required is not None else list(props)}
    return {"type": "function",
            "function": {"name": name, "description": description, "parameters": params}}, fn

_tools = [
    tool("read_file", "Read a source file.", {"path": "relative file path"}, read_file),
    tool("list_files", "List files in a directory.", {"path": "relative directory (default '.')"},
         list_files, required=[]),
]
TOOL_DEFS = [d for d, _ in _tools]
TOOL_FNS = {d["function"]["name"]: fn for d, fn in _tools}

# ------------------------------------------------------------ memory
MAX_SIZE = 6   # when 'recent' reaches this many exchanges...
KEEP = 3       # ...keep this many verbatim and summarise the rest

memory = {"summary": "", "recent": []}   # recent = [{"user": ..., "agent": ...}, ...]

def remember(user_input, reply):
    memory["recent"].append({"user": user_input, "agent": reply})
    if len(memory["recent"]) >= MAX_SIZE:
        old, memory["recent"] = memory["recent"][:-KEEP], memory["recent"][-KEEP:]
        transcript = "\n".join(f"User: {e['user']}\nAgent: {e['agent']}" for e in old)
        r = client.chat.completions.create(
            model=MODEL, max_tokens=500,
            messages=[{"role": "user", "content":
                       f"Existing summary:\n{memory['summary'] or '(none)'}\n\n"
                       f"New conversation:\n{transcript}\n\n"
                       "Write one updated, concise summary. Keep files reviewed, "
                       "issues found and decisions made."}])
        memory["summary"] = r.choices[0].message.content
        print("[memory summarised]")

# ------------------------------------------------------------ agent loop
def chat(user_input):
    system = SYSTEM_PROMPT
    if memory["summary"]:
        system += f"\n\nSummary of the earlier conversation:\n{memory['summary']}"

    messages = [{"role": "system", "content": system}]
    for e in memory["recent"]:
        messages += [{"role": "user", "content": e["user"]},
                     {"role": "assistant", "content": e["agent"]}]
    messages.append({"role": "user", "content": user_input})

    while True:
        resp = client.chat.completions.create(model=MODEL, max_tokens=1024,
                                              messages=messages, tools=TOOL_DEFS)
        msg = resp.choices[0].message

        if not msg.tool_calls:                          # no tools wanted -> final answer
            return msg.content or ""

        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name,
                                                      "arguments": c.function.arguments}}
                                        for c in msg.tool_calls]})
        for c in msg.tool_calls:
            args = json.loads(c.function.arguments or "{}")
            print(f"  tool: {c.function.name}({args})")
            try:
                out = TOOL_FNS[c.function.name](**args)
            except Exception as e:
                out = f"error: {e}"
            messages.append({"role": "tool", "tool_call_id": c.id, "content": out})

if __name__ == "__main__":
    print(f"Code Reviewer Agent ({MODEL}). Ask me to review a file. Ctrl-C to quit.")
    while True:
        try:
            text = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        reply = chat(text)
        print("Reviewer:", reply)
        remember(text, reply)
