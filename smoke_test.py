import json, random, time, urllib.request
URL = "http://localhost:8000/v1/chat/completions"
def chat(body):
    req = urllib.request.Request(URL, json.dumps({"model": "Kolibri-1.1-NVFP4", **body}).encode(), {"Content-Type": "application/json"})
    t = time.time(); d = json.load(urllib.request.urlopen(req, timeout=600)); return d, time.time() - t
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
d, t = chat({"messages": [{"role": "user", "content": "Wie ist das Wetter gerade in Heidelberg?"}], "tools": tools, "max_tokens": 1000})
m = d["choices"][0]["message"]; print("TOOL CALLS:", [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []], f"({t:.1f}s)")
random.seed(1)
words = "Haus Baum Fluss Stadt Wolke Brücke Straße Licht Garten Fenster Berg Wiese".split()
filler = [" ".join(random.choice(words) for _ in range(12)) + "." for _ in range(1200)]
filler.insert(700, "Der geheime Zugangscode für das Archiv lautet BLAUWAL-4711.")
doc = "\n".join(filler)
d, t = chat({"messages": [{"role": "user", "content": doc + "\n\nWie lautet der geheime Zugangscode für das Archiv? Antworte nur mit dem Code."}],
             "max_tokens": 2000, "chat_template_kwargs": {"reasoning_effort": "low"}})
print("LONG CONTEXT prompt_tokens:", d["usage"]["prompt_tokens"], f"({t:.1f}s) ANSWER:", d["choices"][0]["message"]["content"].strip()[:200])
d, t = chat({"messages": [{"role": "user", "content": "Schreibe eine ausführliche Geschichte über einen Kolibri in Heidelberg."}],
             "max_tokens": 1000, "chat_template_kwargs": {"enable_thinking": False}})
print(f"DECODE: {d['usage']['completion_tokens']} tokens in {t:.1f}s = {d['usage']['completion_tokens']/t:.1f} tok/s")
print("STORY START:", d["choices"][0]["message"]["content"].strip()[:300])
