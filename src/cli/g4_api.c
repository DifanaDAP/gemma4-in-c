/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L

#include "g4_chat.h"
#include "json.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define G4_API_HEADER_LIMIT (16u * 1024u)
#define G4_API_BODY_LIMIT   (1024u * 1024u)
#define G4_API_MAX_MESSAGES 64

typedef struct {
    const char *model;
    const char *key_file;
    const char *host;
    unsigned port, context, cache_mb, max_tokens;
    G4Device device;
    int profile;
} ApiOptions;

static volatile sig_atomic_t stop_server;

static void on_signal(int signal_number) { (void)signal_number; stop_server = 1; }

static double monotonic_seconds(void)
{
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return value.tv_sec + value.tv_nsec * 1e-9;
}

static void usage(void)
{
    fputs("usage: g4-api MODEL.gguf --api-key-file FILE [options]\n"
          "  --host IPv4             listen address (default: 127.0.0.1)\n"
          "  --port N                listen port (default: 8080)\n"
          "  --ctx N                 context limit (default: 1024)\n"
          "  --max-tokens-limit N    per-request cap (default: 256)\n"
          "  --expert-cache-mb N|auto  cache budget (default: GPU 3072, CPU 128)\n"
          "  --profile 0|1           emit one JSON timing record per request (default: 0)\n"
          "  --device auto|cpu|gpu   compute backend (cuda/opencl aliases; default: auto)\n", stderr);
}

static int unsigned_value(const char *text, unsigned *value, int allow_zero)
{
    char *end = NULL;
    errno = 0;
    const unsigned long parsed = strtoul(text, &end, 10);
    if (errno || end == text || *end || (!allow_zero && !parsed) || parsed > UINT32_MAX)
        return -1;
    *value = (unsigned)parsed;
    return 0;
}

static int parse_options(int argc, char **argv, ApiOptions *options)
{
    memset(options, 0, sizeof *options);
    if (argc < 4) return -1;
    options->model = argv[1];
    options->host = "127.0.0.1";
    options->port = 8080;
    options->context = 1024;
    options->cache_mb = G4_EXPERT_CACHE_AUTO;
    options->max_tokens = 256;
    options->device = G4_DEVICE_AUTO;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--api-key-file") && i + 1 < argc)
            options->key_file = argv[++i];
        else if (!strcmp(argv[i], "--host") && i + 1 < argc)
            options->host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) {
            if (unsigned_value(argv[++i], &options->port, 0) || options->port > 65535)
                return -1;
        } else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) {
            if (unsigned_value(argv[++i], &options->context, 0)) return -1;
        } else if (!strcmp(argv[i], "--max-tokens-limit") && i + 1 < argc) {
            if (unsigned_value(argv[++i], &options->max_tokens, 0)) return -1;
        } else if (!strcmp(argv[i], "--expert-cache-mb") && i + 1 < argc) {
            const char *value = argv[++i];
            if (!strcmp(value, "auto")) options->cache_mb = G4_EXPERT_CACHE_AUTO;
            else if (unsigned_value(value, &options->cache_mb, 1)) return -1;
        } else if (!strcmp(argv[i], "--profile") && i + 1 < argc) {
            unsigned enabled;
            if (unsigned_value(argv[++i], &enabled, 1) || enabled > 1) return -1;
            options->profile = (int)enabled;
        } else if (!strcmp(argv[i], "--device") && i + 1 < argc) {
            if (g4_device_parse(argv[++i], &options->device)) return -1;
        } else return -1;
    }
    return options->key_file ? 0 : -1;
}

static char *read_key(const char *path)
{
    struct stat info;
    if (stat(path, &info) || !S_ISREG(info.st_mode) || (info.st_mode & 077)) {
        fprintf(stderr, "g4-api: key file must be a regular file with mode 0600\n");
        return NULL;
    }
    FILE *file = fopen(path, "r");
    if (!file) return NULL;
    char line[512];
    char *result = fgets(line, sizeof line, file) ? strdup(line) : NULL;
    fclose(file);
    if (!result) return NULL;
    result[strcspn(result, "\r\n")] = '\0';
    if (strlen(result) < 16 || strlen(result) > 256) {
        fputs("g4-api: API key must contain 16..256 characters\n", stderr);
        free(result);
        return NULL;
    }
    return result;
}

static int constant_equal(const char *left, const char *right)
{
    const size_t a = strlen(left), b = strlen(right), n = a > b ? a : b;
    unsigned diff = (unsigned)(a ^ b);
    for (size_t i = 0; i < n; i++) {
        const unsigned x = i < a ? (unsigned char)left[i] : 0;
        const unsigned y = i < b ? (unsigned char)right[i] : 0;
        diff |= x ^ y;
    }
    return diff == 0;
}

static int send_all(int fd, const char *data, size_t length)
{
    while (length) {
        const ssize_t sent = send(fd, data, length, MSG_NOSIGNAL);
        if (sent <= 0) return -1;
        data += sent;
        length -= (size_t)sent;
    }
    return 0;
}

static int respond(int fd, int status, const char *reason, const char *body)
{
    char header[512];
    const size_t length = strlen(body);
    const int n = snprintf(header, sizeof header,
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n"
        "X-Content-Type-Options: nosniff\r\n\r\n", status, reason, length);
    return n < 0 || (size_t)n >= sizeof header || send_all(fd, header, (size_t)n) ||
           send_all(fd, body, length) ? -1 : 0;
}

static void error_response(int fd, int status, const char *reason, const char *message)
{
    char body[512];
    snprintf(body, sizeof body,
             "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\","
             "\"code\":%d}}", message, status);
    (void)respond(fd, status, reason, body);
}

static int header_value(const char *headers, const char *wanted,
                        char *value_out, size_t value_size)
{
    const char *line = strstr(headers, "\r\n");
    if (!line || !value_out || !value_size) return -1;
    line += 2;
    while (*line) {
        const char *end = strstr(line, "\r\n");
        if (!end || end == line) break;
        const char *colon = memchr(line, ':', (size_t)(end - line));
        if (colon && (size_t)(colon - line) == strlen(wanted) &&
            !strncasecmp(line, wanted, strlen(wanted))) {
            const char *value = colon + 1;
            while (value < end && isspace((unsigned char)*value)) value++;
            const size_t length = (size_t)(end - value);
            if (length >= value_size) return -1;
            memcpy(value_out, value, length);
            value_out[length] = '\0';
            return 0;
        }
        line = end + 2;
    }
    return -1;
}

static char *receive_request(int fd, size_t *header_length, size_t *body_length)
{
    const size_t capacity = G4_API_HEADER_LIMIT + G4_API_BODY_LIMIT + 1;
    char *request = (char *)malloc(capacity);
    if (!request) return NULL;
    size_t used = 0, expected = 0;
    for (;;) {
        if (used == capacity - 1) { free(request); return NULL; }
        const ssize_t got = recv(fd, request + used, capacity - 1 - used, 0);
        if (got <= 0) { free(request); return NULL; }
        used += (size_t)got;
        request[used] = '\0';
        char *separator = strstr(request, "\r\n\r\n");
        if (separator && !expected) {
            *header_length = (size_t)(separator + 4 - request);
            if (*header_length > G4_API_HEADER_LIMIT) { free(request); return NULL; }
            char length_text[64];
            if (!header_value(request, "Content-Length", length_text,
                              sizeof length_text)) {
                char *end = NULL;
                const unsigned long parsed = strtoul(length_text, &end, 10);
                if (end == length_text || *end || parsed > G4_API_BODY_LIMIT) {
                    free(request); return NULL;
                }
                *body_length = (size_t)parsed;
            } else *body_length = 0;
            expected = *header_length + *body_length;
        }
        if (expected && used >= expected) return request;
    }
}

static char *json_escape(const char *text)
{
    const size_t length = strlen(text);
    if (length > (SIZE_MAX - 1) / 6) return NULL;
    char *escaped = (char *)malloc(length * 6 + 1);
    if (!escaped) return NULL;
    size_t at = 0;
    for (size_t i = 0; i < length; i++) {
        const unsigned char c = (unsigned char)text[i];
        if (c == '"' || c == '\\') { escaped[at++] = '\\'; escaped[at++] = (char)c; }
        else if (c == '\n') { escaped[at++] = '\\'; escaped[at++] = 'n'; }
        else if (c == '\r') { escaped[at++] = '\\'; escaped[at++] = 'r'; }
        else if (c == '\t') { escaped[at++] = '\\'; escaped[at++] = 't'; }
        else if (c < 0x20) at += (size_t)sprintf(escaped + at, "\\u%04x", c);
        else escaped[at++] = (char)c;
    }
    escaped[at] = '\0';
    return escaped;
}

static int authorized(char *request, const char *key)
{
    char header[512];
    return !header_value(request, "Authorization", header, sizeof header) &&
           !strncmp(header, "Bearer ", 7) && constant_equal(header + 7, key);
}

static void report_profile(const G4RuntimeStats *stats, double wall_seconds,
                           uint32_t prompt_tokens, uint32_t completion_tokens)
{
    if (!stats || !stats->steps) return;
    const double compute_seconds = stats->embedding_seconds + stats->attention_seconds +
        stats->dense_seconds + stats->routing_seconds + stats->expert_io_seconds +
        stats->expert_compute_seconds + stats->logits_seconds;
    fprintf(stderr,
            "g4-api profile {\"wall_seconds\":%.6f,\"compute_seconds\":%.6f,"
            "\"steps\":%llu,\"seconds_per_step\":%.6f,\"prompt_tokens\":%u,"
            "\"completion_tokens\":%u,\"embedding_seconds\":%.6f,"
            "\"attention_seconds\":%.6f,\"dense_seconds\":%.6f,"
            "\"routing_seconds\":%.6f,\"expert_io_seconds\":%.6f,"
            "\"expert_compute_seconds\":%.6f,\"logits_seconds\":%.6f,"
            "\"expert_gib_read\":%.6f,\"cache_hits\":%llu,\"cache_misses\":%llu}\n",
            wall_seconds, compute_seconds, (unsigned long long)stats->steps,
            compute_seconds / stats->steps, prompt_tokens, completion_tokens,
            stats->embedding_seconds, stats->attention_seconds, stats->dense_seconds,
            stats->routing_seconds, stats->expert_io_seconds,
            stats->expert_compute_seconds, stats->logits_seconds,
            (double)stats->expert_bytes_read / 1024.0 / 1024.0 / 1024.0,
            (unsigned long long)stats->expert_cache_hits,
            (unsigned long long)stats->expert_cache_misses);
}

static int handle_completion(int fd, char *body, G4Chat *chat,
                             const ApiOptions *options)
{
    char *arena = NULL;
    jparser parser = {body, NULL, 0, 0, 0};
    jval *root = j_parse_val(&parser);
    j_ws(&parser);
    if (!root || root->t != J_OBJ || *parser.s) {
        json_free(root); free(arena);
        error_response(fd, 400, "Bad Request", "request body must be a JSON object");
        return -1;
    }
    jval *messages = json_get(root, "messages");
    jval *stream = json_get(root, "stream");
    jval *temperature = json_get(root, "temperature");
    jval *maximum = json_get(root, "max_tokens");
    jval *model = json_get(root, "model");
    if (!maximum) maximum = json_get(root, "max_completion_tokens");
    if (!messages || messages->t != J_ARR || messages->len < 1 ||
        messages->len > G4_API_MAX_MESSAGES ||
        (stream && (stream->t != J_BOOL || stream->boolean)) ||
        (temperature && (temperature->t != J_NUM || !isfinite(temperature->num) ||
                         temperature->num != 0.0)) ||
        (model && (model->t != J_STR || strcmp(model->str, "gemma-4-26b-a4b")))) {
        json_free(root); free(arena);
        error_response(fd, 400, "Bad Request",
                       "messages are required; only stream=false and temperature=0 are supported");
        return -1;
    }
    uint32_t max_tokens = 128;
    if (maximum) {
        if (maximum->t != J_NUM || !isfinite(maximum->num) || maximum->num < 1 ||
            maximum->num > options->max_tokens || maximum->num != (uint32_t)maximum->num) {
            json_free(root); free(arena);
            error_response(fd, 400, "Bad Request", "max_tokens is outside the server limit");
            return -1;
        }
        max_tokens = (uint32_t)maximum->num;
    }
    G4ChatMessage parsed[G4_API_MAX_MESSAGES];
    for (int i = 0; i < messages->len; i++) {
        jval *message = messages->kids[i];
        jval *role = json_get(message, "role");
        jval *content = json_get(message, "content");
        if (!message || message->t != J_OBJ || !role || role->t != J_STR ||
            !content || content->t != J_STR || strlen(content->str) > 256u * 1024u) {
            json_free(root); free(arena);
            error_response(fd, 400, "Bad Request", "each message needs string role and content");
            return -1;
        }
        parsed[i] = (G4ChatMessage){role->str, content->str};
    }

    G4ChatResult result;
    char completion_error[192];
    const double request_started = monotonic_seconds();
    if (g4_chat_complete(chat, parsed, (size_t)messages->len, max_tokens,
                         &result, completion_error, sizeof completion_error)) {
        json_free(root); free(arena);
        error_response(fd, 400, "Bad Request", completion_error);
        return -1;
    }
    if (options->profile)
        report_profile(&chat->runtime.stats, monotonic_seconds() - request_started,
                       result.prompt_tokens, result.completion_tokens);
    char *escaped = json_escape(result.text);
    const size_t response_capacity = escaped ? strlen(escaped) + 1024 : 0;
    char *response = escaped ? (char *)malloc(response_capacity) : NULL;
    if (!response) {
        free(escaped); g4_chat_result_free(&result); json_free(root); free(arena);
        error_response(fd, 500, "Internal Server Error", "response allocation failed");
        return -1;
    }
    const unsigned total = result.prompt_tokens + result.completion_tokens;
    snprintf(response, response_capacity,
        "{\"id\":\"chatcmpl-g4-local\",\"object\":\"chat.completion\","
        "\"created\":%lld,\"model\":\"gemma-4-26b-a4b\",\"choices\":[{"
        "\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
        "\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%u,"
        "\"completion_tokens\":%u,\"total_tokens\":%u}}",
        (long long)time(NULL), escaped, result.stopped_by_eog ? "stop" : "length",
        result.prompt_tokens, result.completion_tokens, total);
    (void)respond(fd, 200, "OK", response);
    free(response); free(escaped); g4_chat_result_free(&result);
    json_free(root); free(arena);
    return 0;
}

static void handle_client(int fd, G4Chat *chat, const ApiOptions *options,
                          const char *key)
{
    const struct timeval timeout = {10, 0};
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
    size_t header_length = 0, body_length = 0;
    char *request = receive_request(fd, &header_length, &body_length);
    if (!request) { error_response(fd, 400, "Bad Request", "invalid or oversized request"); return; }
    char method[8], path[128];
    if (sscanf(request, "%7s %127s", method, path) != 2) {
        free(request); error_response(fd, 400, "Bad Request", "invalid request line"); return;
    }
    if (!strcmp(method, "GET") && !strcmp(path, "/health")) {
        (void)respond(fd, 200, "OK", "{\"status\":\"ok\"}");
    } else if (!authorized(request, key)) {
        error_response(fd, 401, "Unauthorized", "invalid API key");
    } else if (!strcmp(method, "GET") && !strcmp(path, "/v1/models")) {
        (void)respond(fd, 200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":"
                      "\"gemma-4-26b-a4b\",\"object\":\"model\",\"owned_by\":\"local\"}]}");
    } else if (!strcmp(method, "POST") && !strcmp(path, "/v1/chat/completions") &&
               body_length) {
        request[header_length + body_length] = '\0';
        (void)handle_completion(fd, request + header_length, chat, options);
    } else error_response(fd, 404, "Not Found", "endpoint not found");
    free(request);
}

int main(int argc, char **argv)
{
    ApiOptions options;
    if (parse_options(argc, argv, &options)) { usage(); return 2; }
    char *key = read_key(options.key_file);
    if (!key) return 1;
    G4Chat chat;
    fprintf(stderr, "g4-api: loading model on %s...\n", g4_device_name(options.device));
    if (g4_chat_open(&chat, options.model, options.context, options.cache_mb,
                     options.device)) { free(key); return 1; }
    g4_runtime_enable_profile(&chat.runtime, options.profile);

    const int server = socket(AF_INET, SOCK_STREAM, 0);
    int enabled = 1;
    struct sockaddr_in address;
    memset(&address, 0, sizeof address);
    address.sin_family = AF_INET;
    address.sin_port = htons((uint16_t)options.port);
    if (server < 0 || inet_pton(AF_INET, options.host, &address.sin_addr) != 1 ||
        setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof enabled) ||
        bind(server, (struct sockaddr *)&address, sizeof address) || listen(server, 8)) {
        perror("g4-api: listen");
        if (server >= 0) close(server);
        g4_chat_close(&chat); free(key); return 1;
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    fprintf(stderr,
            "g4-api: ready at http://%s:%u (backend %s, expert cache %.1f MiB, "
            "profile %s, serial queue)\n",
            options.host, options.port, chat.runtime.backend.name,
            (double)chat.runtime.expert_cache.bytes / 1024.0 / 1024.0,
            options.profile ? "on" : "off");
    while (!stop_server) {
        const int client = accept(server, NULL, NULL);
        if (client < 0) { if (errno == EINTR) continue; break; }
        handle_client(client, &chat, &options, key);
        close(client);
    }
    close(server);
    g4_chat_close(&chat);
    free(key);
    return 0;
}
