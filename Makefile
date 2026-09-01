# Substantially modified in 2026 from FareedKhan-dev/kimi-k3-in-c.
# Gemma 4 26B-A4B native inference engine. See NOTICE.

CC       ?= cc
BUILD    ?= build
BIN      ?= bin
PREFIX   ?= /usr/local

ENV_FILE ?= .env
-include $(ENV_FILE)

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    ARCH ?= -mcpu=native
  else
    ARCH ?= -march=native
  endif
  OMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)
  OMP_CFLAGS ?= -Xpreprocessor -fopenmp -I$(OMP_PREFIX)/include
  OMP_LDFLAGS ?= -L$(OMP_PREFIX)/lib -lomp
else
  ARCH ?= -march=native
  OMP_CFLAGS ?= -fopenmp
  OMP_LDFLAGS ?= -fopenmp
endif

WARN := -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter
CFLAGS ?= -O3 -std=gnu99 $(WARN) $(ARCH) $(OMP_CFLAGS) -ffp-contract=off
LDFLAGS ?= -lm $(OMP_LDFLAGS)
INCLUDES := -Iinclude/g4 -Isrc/gemma4 -Ithird_party

G4_SRC := src/gemma4/g4_backend.c src/gemma4/g4_gguf.c \
          src/gemma4/g4_ops.c src/gemma4/g4_config.c \
          src/gemma4/g4_bind.c src/gemma4/g4_store.c \
          src/gemma4/g4_gpu_opencl.c src/gemma4/g4_runtime.c \
          src/gemma4/g4_tokenizer.c src/gemma4/g4_chat.c
G4_OBJ := $(patsubst %.c,$(BUILD)/%.o,$(G4_SRC))

CLIS := g4-run g4-inspect g4-tokenize g4-api
TESTS := test_g4_backend test_g4_config test_g4_context \
         test_g4_gguf test_g4_ops test_g4_tokenizer

.PHONY: all test doctor model-download chat api api-key docker-build docker-api docker-api-gpu \
        g4-run g4-inspect g4-tokenize g4-api g4-bench g4-sweep portable debug \
        asan ubsan format install clean help

all: $(addprefix $(BIN)/,$(CLIS))

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BIN):
	@mkdir -p $(BIN)

$(BIN)/g4-run: src/cli/g4_run_tokens.c $(G4_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

$(BIN)/g4-inspect: src/cli/g4_inspect.c $(G4_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

$(BIN)/g4-tokenize: src/cli/g4_tokenize.c $(G4_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

$(BIN)/g4-api: src/cli/g4_api.c $(G4_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

$(BIN)/test_g4_%: tests/unit/test_g4_%.c $(G4_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

g4-run: $(BIN)/g4-run
g4-inspect: $(BIN)/g4-inspect
g4-tokenize: $(BIN)/g4-tokenize
g4-api: $(BIN)/g4-api

test: $(addprefix $(BIN)/,$(TESTS))
	@set -e; for test in $(TESTS); do "$(BIN)/$$test"; done
	@echo "ALL GEMMA 4 TESTS PASSED"

G4_CHAT_MODEL_FILE ?= .g4-model
MODEL_DIR ?= models
G4_MODEL ?= $(shell test -r "$(G4_CHAT_MODEL_FILE)" && sed -n '1p' "$(G4_CHAT_MODEL_FILE)")
G4_DEVICE ?= auto
G4_CONTEXT ?= 4096
G4_MAX_TOKENS ?= 1024
G4_THREADS ?= 4
G4_EXPERT_CACHE_MB ?= auto
G4_PROFILE ?= 0
G4_API_KEY_FILE ?= $(HOME)/.config/g4/api.key
G4_API_HOST ?= 127.0.0.1
G4_API_PORT ?= 8080

G4_CHAT_MODEL ?= $(G4_MODEL)
G4_CHAT_CTX ?= $(G4_CONTEXT)
G4_CHAT_TOKENS ?= $(G4_MAX_TOKENS)
G4_CHAT_THREADS ?= $(G4_THREADS)

doctor:
	bash scripts/g4-doctor.sh

model-download:
	bash scripts/download-model.sh "$(MODEL_DIR)" "$(G4_CHAT_MODEL_FILE)"

chat: $(BIN)/g4-run
	@test -n "$(G4_CHAT_MODEL)" || { \
	  echo "Set G4_CHAT_MODEL=/path/to/model.gguf or put that path in .g4-model"; exit 2; }
	@test -r "$(G4_CHAT_MODEL)" || { echo "Gemma 4 model not found: $(G4_CHAT_MODEL)"; exit 2; }
	OMP_NUM_THREADS=$(G4_CHAT_THREADS) ./$(BIN)/g4-run "$(G4_CHAT_MODEL)" \
	  --interactive --device $(G4_DEVICE) --ctx $(G4_CHAT_CTX) \
	  --expert-cache-mb $(G4_EXPERT_CACHE_MB) --max-tokens $(G4_CHAT_TOKENS) \
	  $(if $(filter 1,$(G4_PROFILE)),--profile,) --quiet

api-key:
	@test -n "$(G4_API_KEY_FILE)" || { echo "G4_API_KEY_FILE is empty"; exit 2; }
	@mkdir -p "$(dir $(G4_API_KEY_FILE))"
	@umask 077; if test -e "$(G4_API_KEY_FILE)"; then \
	  echo "API key already exists: $(G4_API_KEY_FILE)"; \
	else \
	  command -v openssl >/dev/null || { echo "openssl is required"; exit 2; }; \
	  openssl rand -hex 32 > "$(G4_API_KEY_FILE)"; \
	  echo "Created API key: $(G4_API_KEY_FILE)"; \
	fi
	@chmod 600 "$(G4_API_KEY_FILE)"

api: $(BIN)/g4-api
	@test -n "$(G4_MODEL)" || { echo "Set G4_MODEL in .env"; exit 2; }
	@test -r "$(G4_MODEL)" || { echo "Gemma 4 model not found: $(G4_MODEL)"; exit 2; }
	@test -r "$(G4_API_KEY_FILE)" || { \
	  echo "API key not found; run: make api-key"; exit 2; }
	OMP_NUM_THREADS=$(G4_THREADS) ./$(BIN)/g4-api "$(G4_MODEL)" \
	  --api-key-file "$(G4_API_KEY_FILE)" \
	  --host $(G4_API_HOST) --port $(G4_API_PORT) \
	  --device $(G4_DEVICE) --ctx $(G4_CONTEXT) \
	  --expert-cache-mb $(G4_EXPERT_CACHE_MB) --profile $(G4_PROFILE) \
	  --max-tokens-limit $(G4_MAX_TOKENS)

docker-build:
	docker compose build

docker-api:
	docker compose up --build

docker-api-gpu:
	docker compose -f compose.yaml -f compose.gpu.yaml up --build

g4-bench: $(BIN)/g4-run
	@test -n "$(MODEL)" || { echo "set MODEL=/path/to/model.gguf"; exit 2; }
	DEVICE=$(or $(DEVICE),cpu) bash benchmarks/g4-native-baseline.sh "$(MODEL)"

g4-sweep: $(BIN)/g4-run
	@test -n "$(MODEL)" || { echo "set MODEL=/path/to/model.gguf"; exit 2; }
	DEVICE=$(or $(DEVICE),cpu) bash benchmarks/g4-native-sweep.sh "$(MODEL)"

portable:
	$(MAKE) ARCH= BUILD=build-portable BIN=bin-portable all

debug:
	$(MAKE) BUILD=build-debug BIN=bin-debug \
	  CFLAGS="-O0 -g -std=gnu99 $(WARN) $(OMP_CFLAGS) -ffp-contract=off" all

asan:
	$(MAKE) ARCH= BUILD=build-asan BIN=bin-asan \
	  CFLAGS="-O1 -g -std=gnu99 $(WARN) $(OMP_CFLAGS) -fsanitize=address -fno-omit-frame-pointer" \
	  LDFLAGS="-lm $(OMP_LDFLAGS) -fsanitize=address" test

ubsan:
	$(MAKE) ARCH= BUILD=build-ubsan BIN=bin-ubsan \
	  CFLAGS="-O1 -g -std=gnu99 $(WARN) $(OMP_CFLAGS) -fsanitize=undefined -fno-omit-frame-pointer" \
	  LDFLAGS="-lm $(OMP_LDFLAGS) -fsanitize=undefined" test

format:
	clang-format -i include/g4/*.h src/gemma4/*.c src/cli/g4_*.c tests/unit/test_g4_*.c

install: all
	install -d "$(DESTDIR)$(PREFIX)/bin"
	install -m 0755 $(addprefix $(BIN)/,$(CLIS)) "$(DESTDIR)$(PREFIX)/bin/"

clean:
	rm -rf "$(BUILD)" "$(BIN)"

help:
	@echo "make doctor     check build, model, API, Docker, and optional GPU prerequisites"
	@echo "make model-download [MODEL_DIR=...]  explicitly download the official Q4_0 GGUF"
	@echo "make chat       build and start the tuned local auto-backend chat"
	@echo "                model path: G4_CHAT_MODEL=... or first line of .g4-model"
	@echo "make api-key    create the mode-0600 local API key if it is missing"
	@echo "make api        build and start the API using .env"
	@echo "make docker-api start the CPU/auto Docker Compose API"
	@echo "make docker-api-gpu  start Compose with NVIDIA device injection"
	@echo "make all        build g4-run, g4-inspect, g4-tokenize, and g4-api"
	@echo "make test       run all model-free Gemma 4 tests"
	@echo "make g4-bench MODEL=/path/to/model.gguf [DEVICE=cpu|gpu]"
	@echo "make g4-sweep MODEL=/path/to/model.gguf [DEVICE=cpu|gpu]"
