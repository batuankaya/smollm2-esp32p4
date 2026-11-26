/*
 * host_assistant.c - interaktif modun PC testi: firmware'in main/bpe_encode.c + main/assistant.c
 * (+ istege bagli main/llm.c + main/constrained.c) kodunu ve IDF'in cJSON'unu PC'de calistirir.
 * Her cumle icin: cihazdaki prompt kurucu -> token id'leri; model verilirse gramerli greedy
 * uretim (kartla ayni ayarlar) -> cikti metni -> sunucuya gidecek istek govdesi.
 *
 * Kullanim: host_assistant -b bpe.bin -f cumleler.txt [-z tok.bin -m model.bin -g grammar.bin]
 *                          [-n 48] [-S 128] [-e 2]
 * stdout (cumle basina, test/check_interactive_pc.py okur):
 *   CASE: i
 *   TRUNC: 0|1
 *   CLEAN_TEXT: <temizlenmis/kisaltilmis cumle>
 *   PROMPT_IDS: ...
 *   (model ile) GEN_IDS: ...  /  JSON: <cikti>  /  BODY: <istek govdesi>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../main/assistant.h"
#include "../main/bpe_encode.h"
#include "../main/constrained.h"
#include "../main/llm.h"
#include "cJSON.h"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "acilamadi: %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc(n + 1);
    if (!b || fread(b, 1, n, f) != (size_t)n) { fprintf(stderr, "okunamadi: %s\n", path); exit(1); }
    fclose(f);
    ((char *)b)[n] = '\0';
    *size = (size_t)n;
    return b;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    const char *bpe_path = NULL, *sent_path = NULL, *tok_path = NULL, *model_path = NULL, *gpath = NULL;
    int max_new = 48, seq_cap = 128, eos = 2, use_prefix = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        char c = argv[i][1]; const char *v = argv[i + 1];
        if (c == 'b') bpe_path = v;
        else if (c == 'f') sent_path = v;
        else if (c == 'z') tok_path = v;
        else if (c == 'm') model_path = v;
        else if (c == 'g') gpath = v;
        else if (c == 'n') max_new = atoi(v);
        else if (c == 'S') seq_cap = atoi(v);
        else if (c == 'e') eos = atoi(v);
        else if (c == 'P') use_prefix = atoi(v);
        else { fprintf(stderr, "bilinmeyen secenek %s\n", argv[i]); return 1; }
    }
    if (!bpe_path || !sent_path) { fprintf(stderr, "-b ve -f gerekli\n"); return 1; }
    size_t bsize, ssize;
    void *bbuf = read_file(bpe_path, &bsize);
    BpeEncoder enc;
    if (bpe_load(&enc, bbuf, bsize)) { fprintf(stderr, "bpe dosyasi gecersiz\n"); return 2; }

    Transformer t;
    Tokenizer tok;
    CGrammar g;
    void *mbuf = NULL, *tbuf = NULL, *gbuf = NULL;
    int seq_len = seq_cap;
    if (model_path) {
        size_t msize, tsize, gsize;
        mbuf = read_file(model_path, &msize);
        LoadOpts o = { 0, 0, seq_cap, NULL, NULL };
        if (build_transformer_ex(&t, mbuf, msize, &o)) { fprintf(stderr, "model\n"); return 2; }
        seq_len = t.config.seq_len;
        tbuf = read_file(tok_path, &tsize);
        if (build_tokenizer_from_buffer(&tok, tbuf, tsize, t.config.vocab_size)) return 3;
        if (gpath) {
            gbuf = read_file(gpath, &gsize);
            if (cg_load_buffer(&g, gbuf, gsize)) return 4;
        }
    }
    // firmware ile ayni: prompt + max_new - 1 <= seq_len
    int max_prompt = seq_len - max_new + 1;
    int *ids = malloc(seq_len * sizeof(int));
    int *gen = malloc(max_new * sizeof(int));
    if (use_prefix && model_path) { // firmware (app_interactive.c) ile ayni onek
        int *tmp = malloc(seq_len * sizeof(int));
        int np = asst_prefix_ids(&enc, max_prompt, ids, tmp);
        int rc = np > 0 ? llm_prefix_cache_build(&t, ids, np) : -1;
        printf("PREFIX: %d rc=%d\n", np, rc);
        free(tmp);
    }
    char *line = read_file(sent_path, &ssize);
    static char text[ASST_MAX_TEXT * 4], out[1024];
    int idx = 0;
    for (char *p = line; *p;) {
        char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len && p[len - 1] == '\r') len--;
        if (len >= sizeof(text)) len = sizeof(text) - 1;
        memcpy(text, p, len);
        text[len] = '\0';
        p = nl ? nl + 1 : p + strlen(p);
        int trunc;
        int n = asst_build_prompt(&enc, text, ids, max_prompt, &trunc);
        printf("CASE: %d\nTRUNC: %d\nCLEAN_TEXT: %s\nPROMPT_IDS:", idx++, trunc, text);
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\n");
        if (n <= 0 || !model_path) continue;
        GenIdsStats st;
        if (generate_ids(&t, &tok, gpath ? &g : NULL, ids, n, max_new, 1, eos, gen, NULL, NULL, NULL, NULL, &st))
            return 5;
        printf("GEN_IDS:");
        for (int i = 0; i < st.n_gen; i++) printf(" %d", gen[i]);
        asst_output_text(&tok, gen, st.n_gen, eos, out, sizeof(out));
        AsstStats as = { st.n_gen, (st.t_prefill_us + st.t_gen_us) / 1000.0, st.tok_per_s, st.cores };
        char *body = asst_request_body(text, out, &as);
        printf("\nJSON: %s\nBODY: %s\n", out, body ? body : "");
        cJSON_free(body);
        fflush(stdout);
    }
    // sunucu yaniti cozumleyicisi icin kucuk oz-test
    char rep[128];
    int r1 = asst_parse_reply("{\"reply\":\"Alarm kuruldu \\u00e7\",\"ok\":true}", rep, sizeof(rep));
    printf("REPLY_TEST: %d %s\n", r1, rep);
    int r2 = asst_parse_reply("not json", rep, sizeof(rep));
    printf("REPLY_TEST: %d %s\n", r2, rep);
    return 0;
}
