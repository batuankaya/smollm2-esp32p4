/*
 * assistant.c - bkz. assistant.h.
 */
#include "assistant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cJSON.h"

static int is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

static void clean_text(char *s) {
    for (char *p = s; *p; p++)
        if ((unsigned char)*p < 0x20 || *p == 0x7F) *p = ' ';
    size_t n = strlen(s);
    while (n && is_ws(s[n - 1])) s[--n] = '\0';
    size_t a = 0;
    while (s[a] && is_ws(s[a])) a++;
    if (a) memmove(s, s + a, n - a + 1);
}

// Prompt'u kurar; cap'i asarsa -1.
static int build(const BpeEncoder *e, const char *text, int *ids, int cap) {
    static const char *const sys = "system\n" ASST_SYSTEM;
    int n = 0, k;
#define PUT(id) do { if (n >= cap) return -1; ids[n++] = (id); } while (0)
#define ENC(s, l) do { k = bpe_encode(e, (s), (l), ids + n, cap - n); if (k < 0) return -1; n += k; } while (0)
    PUT(e->im_start);
    ENC(sys, strlen(sys));
    PUT(e->im_end);
    ENC("\n", 1);
    PUT(e->im_start);
    {
        // "user\n" + metin tek parca kodlanir (HF'de de ozel token'lar arasi tek parca)
        size_t tl = strlen(text);
        char *u = malloc(tl + 6);
        if (!u) return -1;
        memcpy(u, "user\n", 5);
        memcpy(u + 5, text, tl + 1);
        k = bpe_encode(e, u, tl + 5, ids + n, cap - n);
        free(u);
        if (k < 0) return -1;
        n += k;
    }
    PUT(e->im_end);
    ENC("\n", 1);
    PUT(e->im_start);
    ENC("assistant\n", 10);
#undef PUT
#undef ENC
    return n;
}

int asst_build_prompt(const BpeEncoder *e, char *text, int *ids, int max_prompt, int *truncated) {
    *truncated = 0;
    if (strlen(text) > ASST_MAX_TEXT) {
        size_t n = ASST_MAX_TEXT;
        while (n > 0 && ((unsigned char)text[n] & 0xC0) == 0x80) n--; // UTF-8 karakter sinirinda kes
        text[n] = '\0';
        *truncated = 1;
    }
    clean_text(text);
    if (!text[0]) return -1;
    for (;;) {
        int n = build(e, text, ids, max_prompt);
        if (n >= 0) return n;
        // sigmadi: son kelimeyi (yoksa son karakteri) at
        size_t len = strlen(text);
        char *sp = strrchr(text, ' ');
        if (sp && sp != text) *sp = '\0';
        else {
            while (len > 0 && ((unsigned char)text[len - 1] & 0xC0) == 0x80) len--;
            if (len > 0) len--;
            text[len] = '\0';
        }
        clean_text(text);
        *truncated = 1;
        if (!text[0]) return -2;
    }
}

int asst_prefix_ids(const BpeEncoder *e, int max_prompt, int *ids, int *tmp) {
    char a[32] = "Set an alarm for 7 am", b[32] = "Turn off the light";
    int tr;
    int na = asst_build_prompt(e, a, ids, max_prompt, &tr);
    int nb = asst_build_prompt(e, b, tmp, max_prompt, &tr);
    if (na <= 0 || nb <= 0) return 0;
    return llm_common_prefix(ids, na, tmp, nb);
}

int asst_output_text(const Tokenizer *tok, const int *gen, int n_gen, int eos_id, char *out, size_t cap) {
    size_t n = 0;
    for (int i = 0; i < n_gen && gen[i] != eos_id; i++) {
        int len;
        const char *pc = decode_bytes(tok, gen[i], &len);
        if (n + (size_t)len >= cap) break;
        memcpy(out + n, pc, (size_t)len);
        n += (size_t)len;
    }
    out[n] = '\0';
    while (n && is_ws(out[n - 1])) out[--n] = '\0';
    size_t a = 0;
    while (out[a] && is_ws(out[a])) a++;
    if (a) { memmove(out, out + a, n - a + 1); n -= a; }
    return (int)n;
}

static double round3(double x) { return round(x * 1000.0) / 1000.0; }

char *asst_request_body(const char *text, const char *json, const AsstStats *st) {
    cJSON *root = cJSON_CreateObject();
    if (!root) return NULL;
    cJSON *stats = cJSON_CreateObject();
    if (!stats) { cJSON_Delete(root); return NULL; }
    cJSON_AddStringToObject(root, "source", "esp32p4");
    cJSON_AddStringToObject(root, "text", text);
    cJSON_AddStringToObject(root, "json", json);
    cJSON_AddNumberToObject(stats, "n_tokens", st->n_tokens);
    cJSON_AddNumberToObject(stats, "ms", round3(st->ms));
    cJSON_AddNumberToObject(stats, "tok_s", round3(st->tok_s));
    cJSON_AddNumberToObject(stats, "cores", st->cores);
    cJSON_AddItemToObject(root, "stats", stats);
    char *s = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    return s;
}

int asst_parse_reply(const char *resp, char *out, size_t cap) {
    if (cap == 0) return -1;
    out[0] = '\0';
    cJSON *root = cJSON_Parse(resp);
    if (!root) return -1;
    int rc = -1;
    cJSON *r = cJSON_GetObjectItemCaseSensitive(root, "reply");
    if (cJSON_IsString(r) && r->valuestring) {
        snprintf(out, cap, "%s", r->valuestring);
        rc = 0;
    } else if (r) {
        char *s = cJSON_PrintUnformatted(r);
        if (s) { snprintf(out, cap, "%s", s); cJSON_free(s); rc = 0; }
    }
    cJSON_Delete(root);
    return rc;
}
