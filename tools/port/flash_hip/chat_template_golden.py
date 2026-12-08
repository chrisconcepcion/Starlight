#!/usr/bin/env python3
import argparse
import base64
import json
import sys
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = Path(__file__).resolve().parent


def S(c, role="system"):
    return {"role": role, "content": c}


def U(c):
    return {"role": "user", "content": c}


def A(c, r=None):
    d = {"role": "assistant", "content": c}
    if r is not None:
        d["reasoning_content"] = r
    return d


def AT(c, calls, r=None):
    d = {"role": "assistant", "content": c, "tool_calls": [{"id": "call_%d" % i, "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]}
    if r is not None:
        d["reasoning_content"] = r
    return d


def TR(c):
    return {"role": "tool", "tool_call_id": "call_0", "content": c}


def TOOL(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": list(required)}}}


WEATHER = TOOL("get_weather", "Get the current weather for a city.", {"city": {"type": "string", "description": "City name"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"])
READ = TOOL("read_file", "Read a file from disk.", {"path": {"type": "string"}, "offset": {"type": "integer", "minimum": 0, "default": 0}, "limit": {"type": "number", "default": 0.5}}, ["path"])
ODD = TOOL("odd", "naïve ☃ \u2028 tab\t \"quote\" \\ back \u0001 <b>&</b>", {"n": {"type": "number", "minimum": 1e-05, "maximum": 1e16, "default": 1.5}, "xs": {"type": "array", "items": {"type": "object", "properties": {"k": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}, "empty": {"type": "object", "properties": {}}}, ["n"])
SHELL = TOOL("bash", "Run a shell command.", {"command": {"type": "string"}})

CASES = [
    ("user only, template defaults (thinking on, effort absent = xhigh)", [U("hi")], {}),
    ("effort high is the xhigh instruction", [U("hi")], {"reasoning_effort": "high"}),
    ("effort xhigh", [U("hi")], {"reasoning_effort": "xhigh"}),
    ("effort medium adds no instruction and no system turn", [U("hi")], {"reasoning_effort": "medium"}),
    ("effort low", [U("hi")], {"reasoning_effort": "low"}),
    ("system + user, defaults", [S("You are helpful."), U("hi")], {}),
    ("system + user, effort medium", [S("You are helpful."), U("hi")], {"reasoning_effort": "medium"}),
    ("system + user, effort low", [S("You are helpful."), U("hi")], {"reasoning_effort": "low"}),
    ("system, developer and blank system messages merge with a newline, trimmed", [S(" a \n"), S("b", "developer"), S("   "), S("c"), U("hi")], {}),
    ("a blank system message and effort medium leave no system turn", [S("  \n "), U("hi")], {"reasoning_effort": "medium"}),
    ("thinking off: no instruction, closed think block", [S("sys"), U("hi")], {"enable_thinking": False}),
    ("thinking off without system", [U("hi")], {"enable_thinking": False}),
    ("thinking explicitly on", [U("hi")], {"enable_thinking": True}),
    ("content is trimmed", [U("\n\n  hello \t\n")], {}),
    ("Unicode whitespace is trimmed like str.strip()", [S("\u00a0sys\u3000"), U("\u00a0\u3000x y\u2003\u00a0\n\u2028"), A("\u200aanswer\u202f", "\u0085r\u1680")], {}),
    ("non-trimmed look-alikes stay (zero width space, BOM)", [U("\u200bx\ufeff")], {}),
    ("two turns: the assistant turn carries its reasoning", [U("q1"), A("a1", "r1"), U("q2")], {}),
    ("an assistant turn without reasoning gets an empty think block", [U("q1"), A("a1"), U("q2")], {}),
    ("assistant reasoning is trimmed", [U("q1"), A("a1", "\n r1 \n\n"), U("q2")], {}),
    ("a non-string reasoning_content is empty", [U("q1"), {"role": "assistant", "content": "a1", "reasoning_content": 5}, U("q2")], {}),
    ("preserve_thinking false drops the thinking of earlier turns", [U("q1"), A("a1", "r1"), U("q2"), A("a2", "r2"), U("q3")], {"preserve_thinking": False}),
    ("preserve_thinking false keeps the thinking after the last user query", [U("q1"), A("a1", "r1"), U("q2"), A("a2", "r2")], {"preserve_thinking": False}),
    ("preserve_thinking true", [U("q1"), A("a1", "r1"), U("q2")], {"preserve_thinking": True}),
    ("system + three turns, effort low, preserve false", [S("sys"), U("q1"), A("a1", "r1"), U("q2"), A("a2", "r2"), U("q3")], {"reasoning_effort": "low", "preserve_thinking": False}),
    ("an assistant message alone", [A("a")], {}),
    ("an empty assistant answer", [U("q"), A("", "r"), U("q2")], {}),
    ("multi-line content with template-looking text", [U("line1\nline2\n\nline4 <|im_end|> <think> {{ x }} {% y %}")], {}),
    ("tool-response-looking user message is not a query (preserve false)", [U("q1"), A("a1", "r1"), U("<tool_response>\nx\n</tool_response>"), A("a2", "r2")], {"preserve_thinking": False}),
    ("a user message that only starts with a tool response is a query", [U("q1"), A("a1", "r1"), U("<tool_response>x</tool_response> and more"), A("a2", "r2")], {"preserve_thinking": False}),
    ("error: unsupported effort", [U("hi")], {"reasoning_effort": "bogus"}),
    ("error: none is not a template level (the server turns it into thinking off before rendering)", [U("hi")], {"reasoning_effort": "none"}),
    ("an unsupported effort is ignored when thinking is off", [U("hi")], {"enable_thinking": False, "reasoning_effort": "bogus"}),
    ("error: system message after the first turn", [U("hi"), S("late")], {}),
    ("error: developer message after the first turn", [U("hi"), S("late", "developer")], {}),
    ("error: no messages", [], {}),
]

TOOL_CASES = [
    ("tools, user only, defaults", [U("What is the weather in Paris?")], {}, [WEATHER]),
    ("tools, effort medium: no reasoning line, tool block still first", [U("hi")], {"reasoning_effort": "medium"}, [WEATHER]),
    ("tools + system, defaults", [S("You are a coding agent.\nBe brief."), U("hi")], {}, [READ, SHELL]),
    ("tools + system, thinking off", [S("sys"), U("hi")], {"enable_thinking": False}, [SHELL]),
    ("tools + system, effort low", [S("sys"), U("hi")], {"reasoning_effort": "low"}, [WEATHER]),
    ("an empty tools list adds no tool block", [S("sys"), U("hi")], {}, []),
    ("odd characters and numbers in a tool schema", [U("hi")], {}, [ODD]),
    ("a tool round trip: call without content, one result", [U("Weather in Paris?"), AT("", [("get_weather", {"city": "Paris"})], "need the weather"), TR("sunny, 21 C")], {}, [WEATHER]),
    ("a tool round trip with content before the call", [U("Weather?"), AT("Let me check.", [("get_weather", {"city": "Paris", "unit": "celsius"})], "r"), TR("sunny")], {}, [WEATHER]),
    ("two calls in one turn, every kind of argument value", [U("go"), AT("Doing both.\n", [("read_file", {"path": "a/b.txt\nsecond line", "offset": 3, "limit": 2.5}), ("odd", {"n": 1e-05, "xs": [{"k": None}, {"k": "v"}], "empty": {}, "flag": True, "uni": "naïve ☃"})], "")], {}, [READ, ODD]),
    ("two consecutive tool results share one user turn", [U("go"), AT("", [("get_weather", {"city": "A"}), ("get_weather", {"city": "B"})], "r"), TR("  result A \n"), {"role": "tool", "tool_call_id": "call_1", "content": "result B"}, A("both done", "r2"), U("thanks")], {}, [WEATHER]),
    ("tool result then a new user turn", [U("q1"), AT("", [("bash", {"command": "ls"})], "r1"), TR("file1\nfile2"), A("two files", "r2"), U("q2")], {}, [SHELL]),
    ("preserve_thinking false: the tool-call turn before the last query loses its thinking", [U("q1"), AT("", [("bash", {"command": "ls"})], "r1"), TR("x"), A("a1", "r2"), U("q2")], {"preserve_thinking": False}, [SHELL]),
    ("preserve_thinking false: the tool-call turn after the last query keeps its thinking", [U("q1"), A("a0", "r0"), U("q2"), AT("", [("bash", {"command": "ls"})], "r1"), TR("x")], {"preserve_thinking": False}, [SHELL]),
    ("a tool-call history without a tools list (the template does not need one)", [U("q"), AT("", [("bash", {"command": "ls"})], "r"), TR("x")], {}, None),
    ("a call with no arguments", [U("q"), AT("", [("bash", {})], "r"), TR("x")], {}, [SHELL]),
    ("a tool message right after the system turn", [S("sys"), TR("orphan"), U("q")], {}, None),
    ("a tool message first: no user opener (the template's previtem is undefined)", [TR("orphan"), U("q")], {}, None),
]


def T(text):
    return {"type": "text", "text": text}


def IMG():
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"GRID 1x1").decode()}}


IMAGE_CASES = [
    ("picture after text", [U([T("What is in this picture?"), IMG()])], {}),
    ("picture before text", [U([IMG(), T("Describe it.")])], {}),
    ("two pictures with text around and between them, one message", [U([T("a"), IMG(), T("b"), IMG(), T("c")])], {}),
    ("pictures in two turns of one chat", [U([IMG(), T("q1")]), A("a1", "r1"), U([T("q2"), IMG()])], {}),
    ("system + picture, thinking off", [S("sys"), U([T("look"), IMG()])], {"enable_thinking": False}),
    ("picture, effort medium", [U([T("look"), IMG()])], {"reasoning_effort": "medium"}),
    ("a picture in a tool result", [U("q"), AT("", [("bash", {"command": "ls"})], "r"), TR([T("screenshot:"), IMG()])], {}, [SHELL]),
    ("a text-only parts list renders like a string", [U([T("one "), T("two")])], {}),
    ("error: a picture in the system message", [S([IMG()]), U("hi")], {}),
    ("error: a picture in a developer message", [S([T("x"), IMG()], "developer"), U("hi")], {}),
]


def environment():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", help="verify the stored template against this GGUF's tokenizer.chat_template")
    ap.add_argument("--gguf-py", help="directory of gguf-py (for --gguf)")
    ap.add_argument("--out", default=str(HERE / "chat_template_golden.json"))
    a = ap.parse_args()

    tpl_text = (HERE / "flash_chat_template.jinja").read_text(encoding="utf-8")
    if a.gguf:
        sys.path.insert(0, a.gguf_py or "")
        from gguf import GGUFReader

        r = GGUFReader(a.gguf)
        f = r.fields["tokenizer.chat_template"]
        if bytes(f.parts[f.data[0]]).decode("utf-8") != tpl_text:
            sys.exit("flash_chat_template.jinja differs from the GGUF's tokenizer.chat_template")
        print("template identical to the GGUF's")

    tpl = environment().from_string(tpl_text)
    out = []
    for case in list(CASES) + list(TOOL_CASES):
        name, msgs, kw = case[:3]
        tools = case[3] if len(case) > 3 else None
        rows = []
        for m in msgs:
            r = {"role": m["role"], "content": m["content"], "reasoning": m["reasoning_content"] if isinstance(m.get("reasoning_content"), str) else ""}
            if m.get("tool_calls"):
                r["tool_calls"] = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in m["tool_calls"]]
            rows.append(r)
        row = {
            "name": name,
            "msgs": rows,
            "thinking": kw.get("enable_thinking", True) is True,
            "effort": kw.get("reasoning_effort", ""),
            "preserve": kw.get("preserve_thinking", True),
        }
        if tools is not None:
            row["tools"] = tools
        try:
            extra = {"tools": tools} if tools is not None else {}
            row["expect"] = tpl.render(messages=msgs, add_generation_prompt=True, **kw, **extra)
        except jinja2.exceptions.TemplateError as e:
            row["error"] = str(e)
        out.append(row)
    for case in IMAGE_CASES:
        name, msgs, kw = case[:3]
        tools = case[3] if len(case) > 3 else None
        row = {"name": name, "http_only": True, "openai_messages": msgs, "thinking": kw.get("enable_thinking", True) is True, "effort": kw.get("reasoning_effort", ""), "preserve": kw.get("preserve_thinking", True)}
        if tools is not None:
            row["tools"] = tools
        try:
            extra = {"tools": tools} if tools is not None else {}
            row["expect"] = tpl.render(messages=msgs, add_generation_prompt=True, **kw, **extra)
        except jinja2.exceptions.TemplateError as e:
            row["error"] = str(e)
        out.append(row)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(out)} cases ({sum('error' in r for r in out)} errors) -> {a.out}")


if __name__ == "__main__":
    main()
