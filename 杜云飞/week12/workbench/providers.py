import base64
import json
import os

import httpx

DEEPSEEK = "https://api.deepseek.com"
MIMO = "https://api.xiaomimimo.com/v1/chat/completions"
FLASH = "deepseek-flash"
ASR = "mimo-v2.5-asr"


def deepseek_key():
    return os.getenv("DEEPSEEK_API_KEY")


def mimo_key():
    return os.getenv("xiaomiMIMO_API_KEY") or os.getenv("XIAOMI_MIMO_API_KEY")


def deepseek_headers():
    return {"Authorization": f"Bearer {deepseek_key()}"}


def payload(messages, **options):
    return {"model": FLASH, "thinking": {"type": "disabled"}, "messages": messages, **options}


async def completion(client, messages, **options):
    response = await client.post(f"{DEEPSEEK}/chat/completions", headers=deepseek_headers(),
                                 json=payload(messages, **options))
    response.raise_for_status()
    return response.json()["choices"][0]["message"]


async def generate(client, messages):
    async with client.stream("POST", f"{DEEPSEEK}/chat/completions", headers=deepseek_headers(),
                             json=payload(messages, stream=True, max_tokens=1900)) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            for choice in json.loads(line[6:]).get("choices", []):
                if fragment := choice.get("delta", {}).get("content"):
                    yield fragment


async def search(client, query, learning):
    suffix = " lang:zh" if learning else " site:inovance.com lang:zh"
    response = await client.post(f"{DEEPSEEK}/v1/tools/search", headers=deepseek_headers(),
                                 json={"query": query[:128 - len(suffix)] + suffix, "count": 5,
                                       "need_content": False})
    response.raise_for_status()
    return response.json().get("results", [])


async def transcribe(client, audio, codec):
    encoded = base64.b64encode(audio).decode()
    audio_content = {"format": codec, "data": f"data:audio/{codec};base64,{encoded}"}
    body = {"model": ASR, "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": audio_content}]}]}
    response = await client.post(MIMO, headers={"api-key": mimo_key()}, json=body)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def error_name(error):
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    if isinstance(error, httpx.TimeoutException):
        return "服务响应超时"
    return type(error).__name__
