#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Read-only setup diagnostics for native build, model, API, Docker, and GPU paths.
set -u

ERRORS=0
WARNINGS=0

pass() { printf 'PASS  %s\n' "$1"; }
warn() { printf 'WARN  %s\n' "$1"; WARNINGS=$((WARNINGS + 1)); }
fail() { printf 'FAIL  %s\n' "$1"; ERRORS=$((ERRORS + 1)); }

env_value() {
  local name=$1
  [[ -r .env ]] || return 0
  sed -n "s/^${name}=//p" .env | tail -n 1 | sed 's/^"//; s/"$//'
}

OS_NAME=$(uname -s)
ARCH_NAME=$(uname -m)

case "$OS_NAME:$ARCH_NAME" in
  Linux:x86_64)
    if [[ -r /proc/version ]] && grep -qi microsoft /proc/version; then
      pass "supported platform: Windows WSL2 x86-64"
    else
      pass "validated platform: Linux x86-64"
    fi
    ;;
  Darwin:x86_64)
    pass "experimental platform: macOS Intel x86-64"
    ;;
  Darwin:arm64)
    fail "Apple Silicon is unsupported; current CPU kernels require x86 AVX2"
    ;;
  MINGW*:*|MSYS*:*|CYGWIN*:*)
    fail "native Windows is unsupported; use an x86-64 WSL2 distribution"
    ;;
  *)
    fail "unsupported platform: $OS_NAME $ARCH_NAME (x86-64 is required)"
    ;;
esac

if [[ "$ARCH_NAME" == x86_64 ]]; then
  if [[ "$OS_NAME" == Linux ]] && grep -q -m1 -w avx2 /proc/cpuinfo 2>/dev/null; then
    pass "CPU exposes AVX2"
  elif [[ "$OS_NAME" == Darwin ]] && \
      sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -q -w AVX2; then
    pass "CPU exposes AVX2"
  else
    fail "AVX2 is unavailable; current numeric kernels require it"
  fi
fi

for tool in make curl openssl; do
  if command -v "$tool" >/dev/null; then
    pass "$tool is available"
  else
    fail "$tool is missing"
  fi
done

if command -v sha256sum >/dev/null || command -v shasum >/dev/null; then
  pass "SHA-256 tool is available"
else
  fail "sha256sum or shasum is missing"
fi

CC_BIN=${CC:-cc}
if command -v "$CC_BIN" >/dev/null; then
  TEMP_DIR=$(mktemp -d /tmp/g4-doctor.XXXXXX)
  trap 'rm -rf "$TEMP_DIR"' EXIT
  printf '#include <omp.h>\nint main(void) { return omp_get_max_threads() < 1; }\n' \
    > "$TEMP_DIR/openmp.c"
  if [[ "$OS_NAME" == Darwin ]]; then
    OMP_PREFIX=$(brew --prefix libomp 2>/dev/null || printf /opt/homebrew/opt/libomp)
    OMP_TEST=("$CC_BIN" -std=c99 -Xpreprocessor -fopenmp
      -I"$OMP_PREFIX/include" "$TEMP_DIR/openmp.c"
      -L"$OMP_PREFIX/lib" -lomp -o "$TEMP_DIR/openmp")
  else
    OMP_TEST=("$CC_BIN" -std=c99 -fopenmp "$TEMP_DIR/openmp.c" -o "$TEMP_DIR/openmp")
  fi
  if "${OMP_TEST[@]}" >/dev/null 2>&1; then
    pass "C compiler and OpenMP are working"
  else
    fail "C compiler/OpenMP check failed for $CC_BIN"
  fi
else
  fail "C compiler is missing: $CC_BIN"
fi

MODEL=${G4_MODEL:-}
[[ -n "$MODEL" ]] || MODEL=$(env_value G4_MODEL)
if [[ -z "$MODEL" && -r .g4-model ]]; then
  MODEL=$(sed -n '1p' .g4-model)
fi

if [[ -z "$MODEL" ]]; then
  warn "model is not configured; run make model-download or set G4_MODEL"
elif [[ ! -r "$MODEL" ]]; then
  fail "configured model is not readable"
else
  pass "configured model is readable"
  if [[ -x ./bin/g4-inspect ]]; then
    INSPECT_OUTPUT=$(./bin/g4-inspect "$MODEL" 2>&1)
    if grep -q 'Gemma 4 26B-A4B contract: PASS' <<<"$INSPECT_OUTPUT" && \
        grep -q 'tensor binding: PASS' <<<"$INSPECT_OUTPUT"; then
      pass "model contract and tensor binding"
    else
      fail "model failed g4-inspect validation"
    fi
  else
    warn "bin/g4-inspect is not built; run make all before model validation"
  fi
fi

KEY_FILE=${G4_API_KEY_FILE:-}
[[ -n "$KEY_FILE" ]] || KEY_FILE=$(env_value G4_API_KEY_FILE)
[[ -n "$KEY_FILE" ]] || KEY_FILE="${HOME}/.config/g4/api.key"

if [[ ! -e "$KEY_FILE" ]]; then
  warn "API key is not created; run make api-key after configuring .env"
elif [[ ! -r "$KEY_FILE" ]]; then
  fail "configured API key is not readable"
else
  if [[ "$OS_NAME" == Darwin ]]; then
    KEY_MODE=$(stat -f '%Lp' "$KEY_FILE" 2>/dev/null || printf unknown)
  else
    KEY_MODE=$(stat -c '%a' "$KEY_FILE" 2>/dev/null || printf unknown)
  fi
  if [[ "$KEY_MODE" == 600 || "$KEY_MODE" == 400 ]]; then
    pass "API key exists with private permissions"
  else
    fail "API key permissions must be 600 or 400"
  fi
fi

if command -v docker >/dev/null; then
  pass "Docker CLI is available (optional)"
else
  warn "Docker CLI is unavailable (optional)"
fi

if [[ "$OS_NAME" == Linux ]] && command -v nvidia-smi >/dev/null; then
  pass "NVIDIA driver tools are available (optional)"
elif [[ "$OS_NAME" == Darwin ]]; then
  warn "GPU backend is not supported on macOS; CPU execution remains available"
else
  warn "NVIDIA driver tools are unavailable; CPU fallback remains available"
fi

if [[ "$OS_NAME" == Linux ]] && command -v ldconfig >/dev/null && \
    ldconfig -p 2>/dev/null | grep -q 'libOpenCL.so'; then
  pass "OpenCL loader is available (optional GPU backend)"
elif [[ "$OS_NAME" == Darwin ]]; then
  warn "Linux OpenCL backend is unavailable on macOS"
else
  warn "OpenCL loader is unavailable; CPU fallback remains available"
fi

printf '\nDoctor summary: %d error(s), %d warning(s)\n' "$ERRORS" "$WARNINGS"
((ERRORS == 0))
