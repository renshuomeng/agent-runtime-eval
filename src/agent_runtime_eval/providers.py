"""Explicit opt-in HTTP providers. No network on import or in the demos."""
import json
import os
from dataclasses import dataclass
from urllib.request import Request, urlopen


@dataclass
class MockProvider:
    response: str

    def complete(self, prompt: str) -> str:
        return self.response


def _post(url, headers, body):
    request = Request(url, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", **headers})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


@dataclass
class OpenAIProvider:
    model: str

    def complete(self, prompt: str) -> str:
        data = _post("https://api.openai.com/v1/chat/completions",
                     {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                     {"model": self.model, "messages": [{"role": "user", "content": prompt}]})
        return data["choices"][0]["message"]["content"]


@dataclass
class GeminiProvider:
    model: str

    def complete(self, prompt: str) -> str:
        url = "https://generativelanguage.googleapis.com/v1beta/models/"
        data = _post(url + self.model + ":generateContent",
                     {"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                     {"contents": [{"parts": [{"text": prompt}]}]})
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
