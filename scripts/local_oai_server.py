"""Tiny FastAPI shim that exposes a local Qwen3-14B-Instruct + BGE
embedding model as an OpenAI-compatible HTTP endpoint, so the
benchmark runner can call them as if they were OpenAI.

Run as:
    python scripts/local_oai_server.py --port 9090

Then point any OpenAI-style client at http://localhost:9090/v1 with
model id "qwen3-14b-instruct" (chat) or "bge-small-en-v1.5" (embed).

What this does NOT do:
  - Streaming. Letta's defaults work without streaming for the agent loop.
  - Tool-call format conversion beyond what Qwen2.5-Instruct's chat template
    already handles. Qwen-7B handles OpenAI-style `tools=[...]` natively
    and will emit `tool_calls` in its output. We pass that through.
  - Embedding pooling other than CLS+L2 (which is what BGE wants).

Tested only enough to get Letta's `archival_memory_*` tools to fire on
LongMemEval-style traffic. Patches welcome.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel


# --------- Model loading ---------

_chat_tok = None
_chat_model = None
_emb_tok = None
_emb_model = None
_device = "cpu"


def _load(chat_model: str, embed_model: str) -> None:
    global _chat_tok, _chat_model, _emb_tok, _emb_model, _device
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if _device == "cuda" else torch.float32
    _chat_tok = AutoTokenizer.from_pretrained(chat_model)
    _chat_model = AutoModelForCausalLM.from_pretrained(
        chat_model, torch_dtype=dtype, device_map=_device
    )
    _chat_model.eval()
    _emb_tok = AutoTokenizer.from_pretrained(embed_model)
    _emb_model = AutoModel.from_pretrained(
        embed_model, torch_dtype=dtype if _device == "cuda" else torch.float32
    ).to(_device)
    _emb_model.eval()


# --------- Schemas (subset of OpenAI API) ---------

class ChatMessage(BaseModel):
    role: str
    content: Any | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    tools: list[dict] | None = None
    tool_choice: Any | None = None
    response_format: dict | None = None
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float | None = None
    stream: bool = False


class EmbeddingsRequest(BaseModel):
    model: str
    input: Any  # str or list[str]


# --------- App ---------

app = FastAPI()


@app.get("/v1/models")
def list_models() -> dict:
    return {"object": "list", "data": [
        {"id": "qwen3-14b-instruct", "object": "model"},
        {"id": "bge-small-en-v1.5", "object": "model"},
    ]}


def _generate(prompt: str, max_new: int) -> str:
    import torch

    inputs = _chat_tok(prompt, return_tensors="pt").to(_device)
    try:
        with torch.no_grad():
            out = _chat_model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=_chat_tok.eos_token_id,
            )
        gen = out[0, inputs["input_ids"].shape[1]:]
        text = _chat_tok.decode(gen, skip_special_tokens=True)
    finally:
        # Free KV cache between requests to avoid GPU memory fragmentation
        # creep when serving long, varied prompts (e.g. Letta agent loops).
        del inputs
        if _device == "cuda":
            torch.cuda.empty_cache()
    return text


def _embed_one(text: str) -> list[float]:
    import torch

    enc = _emb_tok(text, padding=True, truncation=True, max_length=512, return_tensors="pt").to(_device)
    with torch.no_grad():
        out = _emb_model(**enc)
    cls = out.last_hidden_state[:, 0]
    cls = torch.nn.functional.normalize(cls, p=2, dim=1)
    return cls[0].detach().to("cpu", dtype=torch.float32).numpy().tolist()


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest) -> dict:
    # Convert messages to dicts the chat template expects.
    msgs: list[dict] = []
    for m in req.messages:
        d: dict[str, Any] = {"role": m.role}
        if isinstance(m.content, list):
            d["content"] = "".join(
                p.get("text", "") if isinstance(p, dict) else str(p)
                for p in m.content
            )
        else:
            d["content"] = m.content or ""
        if m.tool_call_id:
            d["tool_call_id"] = m.tool_call_id
        if m.name:
            d["name"] = m.name
        msgs.append(d)

    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if req.tools:
        template_kwargs["tools"] = req.tools

    # Qwen3 chat template accepts `enable_thinking`; older Qwen2.5 templates
    # ignore unknown kwargs, so this is safe to pass unconditionally.
    template_kwargs.setdefault("enable_thinking", False)

    try:
        prompt = _chat_tok.apply_chat_template(msgs, **template_kwargs)
    except TypeError:
        template_kwargs.pop("enable_thinking", None)
        prompt = _chat_tok.apply_chat_template(msgs, **template_kwargs)
    text = await asyncio.to_thread(_generate, prompt, req.max_tokens)

    # Try to detect Qwen tool-call output. Qwen2.5-Instruct emits tool calls
    # inside <tool_call>...</tool_call> tags when tools are passed.
    tool_calls = None
    finish_reason = "stop"
    if "<tool_call>" in text and "</tool_call>" in text:
        import re

        tool_calls = []
        for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL):
            try:
                payload = json.loads(m.group(1))
                tool_calls.append({
                    "id": f"call_{int(time.time() * 1000)}_{len(tool_calls)}",
                    "type": "function",
                    "function": {
                        "name": payload.get("name", ""),
                        "arguments": json.dumps(payload.get("arguments", {})),
                    },
                })
            except json.JSONDecodeError:
                continue
        if tool_calls:
            finish_reason = "tool_calls"
            # Strip the tags from the visible content.
            text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()

    msg: dict[str, Any] = {"role": "assistant", "content": text or None}
    if tool_calls:
        msg["tool_calls"] = tool_calls

    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {"index": 0, "message": msg, "finish_reason": finish_reason}
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/v1/embeddings")
async def embeddings(req: EmbeddingsRequest) -> dict:
    inputs = req.input if isinstance(req.input, list) else [req.input]
    data = []
    for i, text in enumerate(inputs):
        vec = await asyncio.to_thread(_embed_one, text)
        data.append({"object": "embedding", "index": i, "embedding": vec})
    return {
        "object": "list",
        "data": data,
        "model": req.model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9090)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--chat-model", default="Qwen/Qwen3-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()

    print(f"Loading {args.chat_model} + {args.embed_model} ...")
    _load(args.chat_model, args.embed_model)
    print(f"Ready on {_device}. Serving on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
