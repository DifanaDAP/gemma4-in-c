<!-- Modified in 2026 from the upstream kimi-k3-in-c security policy. -->
# Security

Report vulnerabilities privately through GitHub's vulnerability reporting flow on the
repository that publishes this derivative. Do not include API keys or model files in a
public issue.

## Security boundary

The GGUF checkpoint and API requests are untrusted input. In-scope issues include
out-of-bounds access, integer overflow, unbounded allocation, unsafe JSON parsing,
credential disclosure, authentication bypass, and unintended network exposure.

`g4-api` defaults to `127.0.0.1`, requires a 16-256 character bearer key stored in a
mode-0600 regular file, limits headers and bodies, and serves requests serially. Do not
bind it publicly without an authenticated TLS reverse proxy and a dedicated security
review.

The Compose configuration publishes to host loopback by default, mounts the model and
key read-only, drops Linux capabilities, enables `no-new-privileges`, and uses a read-only
container root filesystem. `.env` contains paths and settings only; never place the key
value in it.

Model weights can intentionally produce hostile or misleading text. Parser checks do
not make model output trustworthy. Model quality, hallucination, and denial of service
from legitimately large inference workloads are outside the parser security boundary.

## Current release limitations

- No fuzzing campaign has yet covered every GGUF and API parser path.
- The local API is not a hardened multi-user service.
- Full-model numeric parity with an independent implementation remains unproven.
- OpenCL initialization and execution can fall back to CPU in `auto` mode; operators
  must inspect the printed backend instead of assuming GPU execution.
