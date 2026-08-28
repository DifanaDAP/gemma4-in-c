<!-- Rewritten in 2026 from the upstream kimi-k3-in-c API documentation. See NOTICE. -->
# Gemma 4 local API

`g4-api` keeps Gemma 4 26B-A4B weights and its bounded expert cache resident, then
exposes a minimal OpenAI-compatible chat-completions endpoint. It is intentionally
localhost-first, serial, greedy-only, and non-streaming.

## Create an API key

Keep credentials outside Git and readable only by the owner:

```bash
mkdir -p ~/.config/g4
umask 077
openssl rand -hex 32 > ~/.config/g4/api.key
chmod 600 ~/.config/g4/api.key
```

The server rejects key files that are accessible by group or other users.

## Start the server

```bash
cd /path/to/gemma4-native-c
MODEL=/path/to/gemma-4-26B-A4B-it-q4_0.gguf
make -j6 g4-api

OMP_NUM_THREADS=4 ./bin/g4-api "$MODEL" \
  --api-key-file ~/.config/g4/api.key \
  --host 127.0.0.1 \
  --port 8080 \
  --device auto \
  --ctx 4096 \
  --max-tokens-limit 1024
```

`auto` selects NVIDIA OpenCL when initialization succeeds and otherwise falls back to
CPU. The startup log is the source of truth for the active backend.

## Health and model discovery

`/health` is public so local supervisors can check liveness. Every `/v1/*` endpoint
requires a bearer token.

```bash
curl http://127.0.0.1:8080/health

API_KEY=$(sed -n '1p' ~/.config/g4/api.key)
curl http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer $API_KEY"
```

## Chat request

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemma-4-26b-a4b",
    "messages": [
      {"role": "system", "content": "Jawab singkat dalam bahasa Indonesia."},
      {"role": "user", "content": "Apa itu API?"}
    ],
    "temperature": 0,
    "max_tokens": 128,
    "stream": false
  }'
```

Supported history is an optional first `system` message followed by alternating
`user`/`assistant` turns and a final `user` turn. The client sends the full history on
every request. Sequence KV state is reset per request; resident weights and the expert
cache stay loaded.

## Compatibility boundary

| Field | Supported value |
| --- | --- |
| `model` | `gemma-4-26b-a4b` |
| `temperature` | `0` only |
| `stream` | `false` only |
| `max_tokens` | Positive value up to the server limit |
| `messages` | Text-only system/user/assistant history |

The endpoint copies the broad OpenAI chat-completions shape, but does not claim full API
compatibility. Tool calls, JSON schemas, sampling, images, audio, logprobs, parallel
requests, and SSE are not implemented.

## Security boundary

- Request bodies are limited to 1 MiB and headers to 16 KiB.
- Each connection has a 10-second socket read/write timeout.
- Inference starts only after the request body is received; model execution is not
  bounded by the socket-read timer.
- The API is a local integration surface, not a production multi-user server.

Do not bind to `0.0.0.0` or forward the port outside the host without an authenticated
TLS reverse proxy, rate limits, request isolation, and a dedicated security review.
