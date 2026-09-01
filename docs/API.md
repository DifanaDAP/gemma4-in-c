<!-- Rewritten in 2026 from the upstream kimi-k3-in-c API documentation. See NOTICE. -->
# Gemma 4 local API

`g4-api` keeps Gemma 4 26B-A4B weights and its bounded expert cache resident, then
exposes a minimal OpenAI-compatible chat-completions endpoint. It is intentionally
localhost-first, serial, greedy-only, and non-streaming.

## Configure once

Copy the public template, then set absolute host paths:

```bash
cd /path/to/gemma4-native-c
cp .env.example .env
```

Example:

```dotenv
G4_MODEL=/absolute/path/to/gemma-4-26B-A4B-it-q4_0.gguf
G4_API_KEY_FILE=/home/you/.config/g4/api.key
G4_API_HOST=127.0.0.1
G4_API_PORT=8080
G4_DEVICE=auto
G4_CONTEXT=4096
G4_MAX_TOKENS=1024
G4_THREADS=4
G4_EXPERT_CACHE_MB=auto
G4_PROFILE=0
```

`.env` is ignored by Git. Store only the API-key file path there, never the secret value.

## Create an API key

Keep credentials outside Git and readable only by the owner:

```bash
mkdir -p ~/.config/g4
umask 077
openssl rand -hex 32 > ~/.config/g4/api.key
chmod 600 ~/.config/g4/api.key
```

The equivalent repository command uses `G4_API_KEY_FILE` from `.env` and never replaces
an existing key:

```bash
make api-key
```

The server rejects key files that are accessible by group or other users.

## Start the server

```bash
cd /path/to/gemma4-native-c
make api
```

`make api` builds the binary and reads the model, key-file, host, port, device, context,
token limit, thread count, expert-cache budget, and profiling switch from `.env`.
`G4_EXPERT_CACHE_MB=auto` selects 3,072 MiB for a working GPU backend and 128 MiB for
CPU; use an explicit non-negative MiB value for controlled comparisons. `Ctrl+C` stops
the server. The expanded manual command remains available through `make -n api` for
diagnosis.

`auto` selects NVIDIA OpenCL when initialization succeeds and otherwise falls back to
CPU. The startup log is the source of truth for the active backend.

## Docker Compose

Docker uses the same `.env`, mounts the model and key read-only, runs with all Linux
capabilities dropped, and publishes the API only on `G4_API_HOST`.

```bash
# CPU or automatic fallback
make docker-api

# NVIDIA device injection for the OpenCL backend
make docker-api-gpu
```

Run in the background when desired:

```bash
docker compose up --build -d
docker compose logs -f api
docker compose down
```

For NVIDIA, install/configure NVIDIA Container Toolkit on the host and require a working
host `nvidia-smi`. The GPU overlay asks Docker to inject the host driver libraries and
devices; the server log must still say `backend gpu-opencl`. If it says `cpu-avx2`, the
API is healthy but GPU acceleration was not selected.

The container listens on `0.0.0.0:8080` internally because Docker needs to forward the
port. The host publication remains `127.0.0.1:8080` by default. Do not change
`G4_API_HOST` to a public interface without the protections described below.

## Request profiling

Set `G4_PROFILE=1` before starting the native or Compose service. Every successful chat
request then emits one `g4-api profile {...}` JSON record to stderr. It separates wall
time from measured inference phases and includes seconds per step, expert I/O/compute,
bytes read, and cache hit/miss counts. Profiling is off by default because it performs
monotonic-clock sampling throughout each layer.

Treat API profiling as a diagnostic mode. Compare runs only with the same prompt,
generation limit, context, thread count, cache policy, device, and storage state.

## Health and model discovery

`/health` is public so local supervisors can check liveness. Every `/v1/*` endpoint
requires a bearer token.

```bash
curl http://127.0.0.1:8080/health

API_KEY=$(sed -n '1p' ~/.config/g4/api.key)
curl http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer $API_KEY"
```

Third-party application settings are:

```text
Provider : OpenAI-compatible / Custom OpenAI
Base URL : http://127.0.0.1:8080/v1
Model    : gemma-4-26b-a4b
API Key  : contents of G4_API_KEY_FILE
```

An application running inside the same Compose network uses
`http://api:8080/v1` instead of the host loopback URL.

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
