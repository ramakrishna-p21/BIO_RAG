from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional, Dict, Any

import requests


@dataclass
class LlamaConfig:
    model: str = "llama3.2:3b"
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 512
    seed: Optional[int] = None
    base_url: str = "http://localhost:11434"


def call_llama_ollama(
    system_prompt: str,
    user_prompt: str,
    cfg: LlamaConfig,
) -> str:
    """
    Call a local Llama model served by Ollama using the /api/generate endpoint.

    We combine the system and user prompts into a single text prompt.
    """
    url = f"{cfg.base_url}/api/generate"

    # Simple combined prompt. You can tweak this formatting later if you like.
    full_prompt = (
        f"System:\n{system_prompt}\n\n"
        f"User:\n{user_prompt}\n\n"
        "Assistant:"
    )

    payload: Dict[str, Any] = {
        "model": cfg.model,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "num_predict": cfg.max_tokens,
        },
    }

    if cfg.seed is not None:
        payload["options"]["seed"] = cfg.seed

    resp = requests.post(url, json=payload, timeout=300)

    if resp.status_code != 200:
        # Print Ollama's error message to help debug if something goes wrong
        try:
            print("Ollama error response:", resp.text)
        except Exception:
            pass
        resp.raise_for_status()

    data = resp.json()
    # /api/generate returns {"response": "...", "done": true, ...}
    text = data.get("response", "")
    return text.strip()
