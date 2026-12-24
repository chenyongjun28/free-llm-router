#!/usr/bin/env python3
"""free-llm-router: batch LLM calls with automatic provider fallback.

Built for a personal data-generation pipeline that runs on free-tier LLM
APIs. Free tiers rate-limit aggressively (HTTP 429) and time out at the
worst moments, so every prompt is tried against an ordered list of
OpenAI-compatible providers: if one is rate-limited or fails, the next
one takes over. Progress is checkpointed after every row, so an
interrupted run resumes where it left off, and duplicate outputs are
dropped by content hash.

Standard library only. API keys are read from environment variables;
they never live in config files or code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------

class ProviderError(Exception):
    """A provider call failed. `status` is the HTTP status if known."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status

    @property
    def rate_limited(self):
        return self.status == 429


@dataclass
class Provider:
    name: str
    base_url: str           # e.g. "https://api.example.com/v1"
    model: str
    api_key_env: str        # name of the env var holding the key
    timeout: float = 120.0
    max_tokens: int = 2048
    temperature: float = 0.7

    @property
    def api_key(self):
        return os.environ.get(self.api_key_env, "")


def load_providers(path):
    """Load provider definitions from a JSON file.

    The file lists base URLs, models and the *names* of the environment
    variables that hold the keys -- never the keys themselves.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    providers = []
    for entry in raw:
        providers.append(Provider(
            name=entry["name"],
            base_url=entry["base_url"].rstrip("/"),
            model=entry["model"],
            api_key_env=entry["api_key_env"],
            timeout=float(entry.get("timeout", 120)),
            max_tokens=int(entry.get("max_tokens", 2048)),
            temperature=float(entry.get("temperature", 0.7)),
        ))
    if not providers:
        raise ValueError(f"no providers defined in {path}")
    return providers


def http_transport(provider, prompt):
    """One OpenAI-compatible chat completion via urllib."""
    if not provider.api_key:
        raise ProviderError(
            f"{provider.name}: env var {provider.api_key_env} is not set")
    payload = json.dumps({
        "model": provider.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": provider.max_tokens,
        "temperature": provider.temperature,
    }).encode("utf-8")
    req = urllib.request.Request(
        provider.base_url + "/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {provider.api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=provider.timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise ProviderError(f"{provider.name}: HTTP {e.code}", status=e.code)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProviderError(f"{provider.name}: {e}")
    try:
        return obj["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise ProviderError(f"{provider.name}: unexpected response shape")


# --------------------------------------------------------------------------
# Router: ordered fallback with a cooldown for rate-limited providers
# --------------------------------------------------------------------------

@dataclass
class Router:
    providers: list
    transport: object = http_transport
    cooldown: float = 60.0      # seconds to skip a provider after a 429
    _cooling_until: dict = field(default_factory=dict)

    def call(self, prompt):
        """Try providers in order; return (content, provider_name).

        A rate-limited (429) provider is put on cooldown so the next
        prompts go straight to a provider that is still answering,
        instead of paying a failed request every time.
        """
        errors = []
        now = time.monotonic()
        ordered = sorted(
            self.providers,
            key=lambda p: self._cooling_until.get(p.name, 0) > now)
        for provider in ordered:
            try:
                return self.transport(provider, prompt), provider.name
            except ProviderError as e:
                errors.append(str(e))
                if e.rate_limited:
                    self._cooling_until[provider.name] = (
                        time.monotonic() + self.cooldown)
        raise ProviderError("all providers failed: " + "; ".join(errors))


# --------------------------------------------------------------------------
# Tolerant parsing of model output
# --------------------------------------------------------------------------

def parse_json_items(content):
    """Parse a JSON array out of model output, tolerating damage.

    Handles markdown fences, prose around the array, trailing commas,
    and -- the common free-tier failure -- a response truncated
    mid-array: complete objects are salvaged, the broken tail dropped.
    Returns a list of dicts, or None if nothing usable was found.
    """
    if not content:
        return None
    s = content.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    a, z = s.find("["), s.rfind("]")
    if a >= 0 and z > a:
        s = s[a:z + 1]
    for cand in (s, re.sub(r",\s*([\]}])", r"\1", s)):
        try:
            value = json.loads(cand)
            if isinstance(value, list):
                return [v for v in value if isinstance(v, dict)] or None
        except ValueError:
            pass
    # Salvage complete objects from a truncated / invalid array.
    items, decoder, i = [], json.JSONDecoder(), 0
    while i < len(s):
        j = s.find("{", i)
        if j < 0:
            break
        try:
            obj, end = decoder.raw_decode(s[j:])
            if isinstance(obj, dict):
                items.append(obj)
            i = j + end
        except ValueError:
            i = j + 1
    return items or None


def norm_hash(text):
    """Hash of text with whitespace and case normalized away."""
    normalized = re.sub(r"\s+", "", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Batch runner with checkpoint / resume / dedup
# --------------------------------------------------------------------------

def _save_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_checkpoint(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return set(data.get("done_ids", [])), set(data.get("hashes", []))
    return set(), set()


def run_batch(router, input_path, output_path, checkpoint_path=None,
              expect_json=False, limit=None):
    """Run prompts from a JSONL file, appending results to another.

    Input rows:  {"id": "optional", "prompt": "..."}
    Output rows: {"id": ..., "provider": ..., "content": "..."}
    With expect_json, each model reply is parsed as a JSON array and
    every item becomes its own output row ({"id", "provider", "item"}).

    Rows already in the checkpoint are skipped, so re-running the same
    command after a crash or a rate-limit wall resumes instead of
    redoing (and re-paying for) finished work. Duplicate contents are
    dropped by normalized hash, across runs as well as within one.
    """
    done_ids, seen_hashes = _load_checkpoint(checkpoint_path)
    stats = {"done": 0, "skipped": 0, "duplicates": 0, "failed": 0,
             "by_provider": {}}

    with open(input_path, encoding="utf-8") as fin, \
            open(output_path, "a", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_id = str(row.get("id") or norm_hash(row["prompt"])[:16])
            if row_id in done_ids:
                stats["skipped"] += 1
                continue
            if limit is not None and stats["done"] >= limit:
                break
            try:
                content, provider_name = router.call(row["prompt"])
            except ProviderError:
                stats["failed"] += 1
                continue  # not checkpointed: a later run retries it

            if expect_json:
                items = parse_json_items(content)
                if not items:
                    stats["failed"] += 1
                    continue
                payloads = [{"id": row_id, "provider": provider_name,
                             "item": item} for item in items]
                texts = [json.dumps(item, ensure_ascii=False, sort_keys=True)
                         for item in items]
            else:
                payloads = [{"id": row_id, "provider": provider_name,
                             "content": content}]
                texts = [content]

            wrote = False
            for payload, text in zip(payloads, texts):
                h = norm_hash(text)
                if h in seen_hashes:
                    stats["duplicates"] += 1
                    continue
                seen_hashes.add(h)
                fout.write(json.dumps(payload, ensure_ascii=False) + "\n")
                wrote = True
            fout.flush()
            done_ids.add(row_id)
            stats["done"] += 1
            if wrote:
                stats["by_provider"][provider_name] = (
                    stats["by_provider"].get(provider_name, 0) + 1)
            if checkpoint_path:
                _save_json_atomic(checkpoint_path, {
                    "done_ids": sorted(done_ids),
                    "hashes": sorted(seen_hashes),
                })
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="free-llm-router",
        description="Batch LLM calls with automatic provider fallback.")
    parser.add_argument("--providers", required=True,
                        help="JSON file listing providers (see examples/)")
    parser.add_argument("--input", required=True,
                        help='JSONL prompts: {"id": "...", "prompt": "..."}')
    parser.add_argument("--output", required=True,
                        help="JSONL results (appended to, safe to resume)")
    parser.add_argument("--checkpoint",
                        help="checkpoint JSON for resume + dedup state")
    parser.add_argument("--expect-json", action="store_true",
                        help="parse each reply as a JSON array of items")
    parser.add_argument("--limit", type=int,
                        help="stop after this many completed rows")
    parser.add_argument("--cooldown", type=float, default=60.0,
                        help="seconds to skip a provider after a 429")
    args = parser.parse_args(argv)

    router = Router(load_providers(args.providers), cooldown=args.cooldown)
    stats = run_batch(router, args.input, args.output,
                      checkpoint_path=args.checkpoint,
                      expect_json=args.expect_json, limit=args.limit)
    print(json.dumps(stats, ensure_ascii=False))
    return 1 if stats["failed"] and not stats["done"] else 0


if __name__ == "__main__":
    sys.exit(main())
