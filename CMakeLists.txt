# Substantially modified in 2026 from FareedKhan-dev/kimi-k3-in-c. See NOTICE.
cmake_minimum_required(VERSION 3.16)

project(gemma4-native-c
  VERSION 0.1.0
  DESCRIPTION "Low-memory Gemma 4 26B-A4B inference in C"
  LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

option(G4_NATIVE_ARCH "Tune kernels for the build machine" ON)
option(G4_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

find_package(OpenMP)

add_library(g4_flags INTERFACE)
target_compile_options(g4_flags INTERFACE
  -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter
  -ffp-contract=off)

if(G4_NATIVE_ARCH)
  if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    target_compile_options(g4_flags INTERFACE -mcpu=native)
  elseif(NOT MSVC)
    target_compile_options(g4_flags INTERFACE -march=native)
  endif()
endif()

if(G4_SANITIZE)
  target_compile_options(g4_flags INTERFACE
    -fsanitize=address,undefined -fno-omit-frame-pointer -g)
  target_link_options(g4_flags INTERFACE -fsanitize=address,undefined)
endif()

add_library(g4 STATIC
  src/gemma4/g4_backend.c
  src/gemma4/g4_gguf.c
  src/gemma4/g4_ops.c
  src/gemma4/g4_config.c
  src/gemma4/g4_bind.c
  src/gemma4/g4_store.c
  src/gemma4/g4_gpu_opencl.c
  src/gemma4/g4_runtime.c
  src/gemma4/g4_tokenizer.c
  src/gemma4/g4_chat.c)

target_include_directories(g4 PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include/g4
  ${CMAKE_CURRENT_SOURCE_DIR}/src/gemma4)
target_link_libraries(g4 PUBLIC g4_flags m ${CMAKE_DL_LIBS})
if(OpenMP_C_FOUND)
  target_link_libraries(g4 PUBLIC OpenMP::OpenMP_C)
endif()

function(g4_cli target output source)
  add_executable(${target} ${source})
  set_target_properties(${target} PROPERTIES OUTPUT_NAME ${output})
  target_link_libraries(${target} PRIVATE g4)
endfunction()

g4_cli(g4_run g4-run src/cli/g4_run_tokens.c)
g4_cli(g4_inspect g4-inspect src/cli/g4_inspect.c)
g4_cli(g4_tokenize g4-tokenize src/cli/g4_tokenize.c)
g4_cli(g4_api g4-api src/cli/g4_api.c)
target_include_directories(g4_api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

enable_testing()
foreach(name backend config context gguf ops tokenizer)
  add_executable(test_g4_${name} tests/unit/test_g4_${name}.c)
  target_link_libraries(test_g4_${name} PRIVATE g4)
  add_test(NAME g4_${name} COMMAND test_g4_${name})
endforeach()

install(TARGETS g4_run g4_inspect g4_tokenize g4_api
        RUNTIME DESTINATION bin)
