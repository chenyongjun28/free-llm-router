# free-llm-router

Batch LLM calls with automatic provider fallback, built for free-tier APIs.

Free tiers are generous with quota and ruthless with rate limits: a batch
job that works at 9:00 gets HTTP 429 at 9:05, times out mid-response, or
returns a JSON array truncated halfway through. This tool treats that as
the normal case instead of an exception:

- **Ordered fallback** — every prompt is tried against a list of
  OpenAI-compatible providers in order. A 429, a timeout, or any other
  failure moves on to the next provider automatically.
- **Cooldown** — a provider that just rate-limited you is skipped for a
  while, so later prompts go straight to a provider that still answers.
- **Checkpoint / resume** — progress is saved after every row. Kill the
  job, lose the network, hit a rate-limit wall: re-running the same
  command picks up where it left off instead of redoing finished work.
  Rows that failed everywhere are retried on the next run.
- **Dedup** — duplicate outputs are dropped by a whitespace- and
  case-normalized content hash, across runs as well as within one.
- **Tolerant JSON parsing** — with `--expect-json`, replies are parsed as
  JSON arrays even when wrapped in markdown fences or prose, and complete
  objects are salvaged from a truncated array instead of losing the batch.

Zero dependencies: Python 3.10+ standard library only.

## Background

This is a cleaned-up version of the pipeline behind a personal
data-generation project that produced roughly 40,000 rows of training data
across several free-tier LLM APIs. No single free tier could carry the
job — each one rate-limited or stalled at some point — so the pipeline
learned to treat providers as interchangeable and failures as routine.
This repo is that routing/checkpoint/dedup core, generalized.

## Usage

1. Describe your providers in a JSON file. Keys are **not** in this file —
   only the names of the environment variables that hold them:

   ```json
   [
     {
       "name": "provider-a",
       "base_url": "https://api.example.com/v1",
       "model": "some-model",
       "api_key_env": "PROVIDER_A_API_KEY"
     },
     {
       "name": "provider-b",
       "base_url": "https://api.another-example.com/v1",
       "model": "another-model",
       "api_key_env": "PROVIDER_B_API_KEY",
       "timeout": 180,
       "max_tokens": 4096
     }
   ]
   ```

   Any OpenAI-compatible endpoint works the same way. For example, the
   Grok API exposes an OpenAI-compatible interface, so it can be added as
   just another entry in the list:

   ```json
   {
     "name": "grok",
     "base_url": "https://api.x.ai/v1",
     "model": "grok-4",
     "api_key_env": "XAI_API_KEY"
   }
   ```

   (Example configuration only — check the provider's current docs for
   the right base URL and model name.)

2. Export the keys and prepare prompts as JSONL, one per line:

   ```bash
   export PROVIDER_A_API_KEY="..."
   export PROVIDER_B_API_KEY="..."
   ```

   ```json
   {"id": "row-1", "prompt": "Write a haiku about autumn."}
   {"id": "row-2", "prompt": "Summarize: ..."}
   ```

   The `id` is optional; without one, a hash of the prompt is used.

3. Run:

   ```bash
   python3 free_llm_router.py \
     --providers examples/providers.example.json \
     --input examples/prompts.jsonl \
     --output out.jsonl \
     --checkpoint checkpoint.json
   ```

   Output rows look like
   `{"id": "row-1", "provider": "provider-a", "content": "..."}`.
   The `provider` field records which provider actually answered, which
   is handy when comparing quality across free tiers.

4. For structured generation, ask the model for a JSON array and add
   `--expect-json`: each item becomes its own output row
   (`{"id": ..., "provider": ..., "item": {...}}`), with truncated
   replies salvaged rather than discarded.

Re-running the same command resumes from the checkpoint: finished rows
are skipped, failed rows are retried, and duplicates are dropped.

### Options

| Flag | Meaning |
|---|---|
| `--providers` | provider list JSON (required) |
| `--input` | JSONL prompts (required) |
| `--output` | JSONL results, appended to (required) |
| `--checkpoint` | checkpoint file for resume + dedup state |
| `--expect-json` | parse each reply as a JSON array of items |
| `--limit N` | stop after N completed rows |
| `--cooldown S` | seconds to skip a provider after a 429 (default 60) |

## Tests

Offline, no keys or network needed:

```bash
python3 -m unittest discover -s tests -v
```

## 中文说明

这是从一个真实跑完约 4 万行数据生成的个人管线里抽出来的核心：免费
LLM API 额度大但限流凶（429、超时、JSON 被截断都是常态），所以管线
按顺序在一组 OpenAI 兼容的 provider 之间自动切换兜底，限流的先冷却
跳过；每行都落 checkpoint，断了重跑同一条命令即可续上，失败的行下
次自动重试；输出按内容哈希去重。零依赖，只用 Python 标准库，API key
只从环境变量读，不进配置文件。

## License

MIT
