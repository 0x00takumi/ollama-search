# ollama-search

A minimal, zero-dependency (Python standard library only) CLI chat client that gives local Ollama models Web search via self-hosted SearXNG — or offline local document retrieval (`--docs`) — designed with explicit Indirect Prompt Injection (IPI) mitigations.

## Quick start

```bash
export SEARXNG_SECRET=$(openssl rand -hex 32)
docker compose up -d
curl -s 'http://127.0.0.1:8888/search?q=test&format=json' | head -c 300
python3 chat.py
```

| Option | Description |
|---|---|
| `--model NAME` | Ollama model to use (default: `qwen3:8b`) |
| `--think` | Enable reasoning/thinking mode (may improve accuracy; slower on CPU) |
| `--show-thinking` | Enable thinking mode and print reasoning tokens to `stderr` |
| `--docs DIR` | Search local `.md` / `.txt` files under `DIR` instead of Web search |

In `--docs` mode, only the most relevant text chunks are sent to the model, and no search queries ever leave the machine.

Endpoints can be customized with the `OLLAMA_URL` and `SEARXNG_URL` environment variables.

## Security & IPI threat-model design

Search results and external documents are untrusted inputs and a primary vector for **Indirect Prompt Injection (IPI)**. This client reduces the attack surface in code rather than relying solely on prompts:

- **No tools exposed to the model**: search is executed by Python code at most once per user question (the model only outputs a structured JSON search plan before retrieval).
- **Snippets only**: only truncated search snippets (`MAX_SNIPPET_CHARS`) are passed to the model; full web pages are never fetched.
- **No untrusted persistence in history**: search results and retrieved document chunks are excluded from conversation history so injected payloads cannot linger across turns.
- **Localhost-only SearXNG**: `docker-compose.yml` binds SearXNG strictly to `127.0.0.1:8888`.

System-prompt warnings are treated as defense-in-depth mitigations, not a hard security boundary. Note that in Web search mode, search queries are forwarded by SearXNG to upstream search engines.

## Tests

Runs offline with a local mock HTTP server (no Ollama or SearXNG required):

```bash
python3 -m unittest test_chat.py
```

## License

MIT — see [LICENSE](LICENSE).

---

日本語の README は [`README.ja.md`](README.ja.md) にあります。
