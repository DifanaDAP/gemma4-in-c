# Substantially modified in 2026 from FareedKhan-dev/kimi-k3-in-c.
# Gemma 4 26B-A4B native inference engine. See NOTICE.

CC       ?= cc
BUILD    ?= build
BIN      ?= bin
PREFIX   ?= /usr/local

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

.PHONY: all test chat g4-run g4-inspect g4-tokenize g4-api g4-bench \
        portable debug asan ubsan format install clean help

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
G4_CHAT_MODEL ?= $(shell test -r "$(G4_CHAT_MODEL_FILE)" && sed -n '1p' "$(G4_CHAT_MODEL_FILE)")
G4_CHAT_CTX ?= 4096
G4_CHAT_TOKENS ?= 1024
G4_CHAT_THREADS ?= 4

chat: $(BIN)/g4-run
	@test -n "$(G4_CHAT_MODEL)" || { \
	  echo "Set G4_CHAT_MODEL=/path/to/model.gguf or put that path in .g4-model"; exit 2; }
	@test -r "$(G4_CHAT_MODEL)" || { echo "Gemma 4 model not found: $(G4_CHAT_MODEL)"; exit 2; }
	OMP_NUM_THREADS=$(G4_CHAT_THREADS) ./$(BIN)/g4-run "$(G4_CHAT_MODEL)" \
	  --interactive --device auto --ctx $(G4_CHAT_CTX) \
	  --max-tokens $(G4_CHAT_TOKENS) --quiet

g4-bench: $(BIN)/g4-run
	@test -n "$(MODEL)" || { echo "set MODEL=/path/to/model.gguf"; exit 2; }
	DEVICE=$(or $(DEVICE),cpu) bash benchmarks/g4-native-baseline.sh "$(MODEL)"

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
	@echo "make chat       build and start the tuned local auto-backend chat"
	@echo "                model path: G4_CHAT_MODEL=... or first line of .g4-model"
	@echo "make all        build g4-run, g4-inspect, g4-tokenize, and g4-api"
	@echo "make test       run all model-free Gemma 4 tests"
	@echo "make g4-bench MODEL=/path/to/model.gguf [DEVICE=cpu|gpu]"
