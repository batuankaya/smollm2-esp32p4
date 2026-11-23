/*
 * run.c ve runq.c'nin ortak parcalari: decode-only tokenizer, girdi token
 * listesi okuma, greedy (argmax) ve uretim dongusu.
 *
 * Karpathy llama2.c'den turetilmistir (MIT lisansi, bkz. LICENSE_llama2c):
 *   https://github.com/karpathy/llama2.c  (run.c / runq.c)
 *
 * Degisiklikler:
 *  - Tokenizer yalnizca decode yapar. tokenizer.bin formati llama2.c ile ayni
 *    (max_token_length, sonra her token icin score, len, baytlar) ama baytlar
 *    byte-level BPE eslemesi cozulmus ham UTF-8 baytlaridir. llama2.c'deki
 *    "<0xXX>" ayristirma ve BOS sonrasi bosluk silme kurallari kaldirildi.
 *  - Encode yok: prompt token id'leri -i "1,2,3" veya -f dosya ile verilir
 *    (PC'de Python/HF tokenizer ile uretilir).
 *  - Sampler yok: yalnizca greedy (argmax). Esitlikte kucuk id kazanir
 *    (torch.argmax ile ayni).
 *  - Istenirse her adimin logit'leri ikili dosyaya yazilir (-l), PC
 *    karsilastirmasi icin.
 *  - -g grammar.bin: JSON grameriyle kisitli cozumleme (constrained.c).
 *    Her adimda izinsiz token'larin logit'i -inf yapilir, sonra argmax.
 */
#ifndef C_REF_COMMON_H
#define C_REF_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "constrained.h"
#if defined _WIN32
#include <fcntl.h>
#include <io.h>
#endif

/* ------------------------------------------------------------------------- */
/* Decode-only tokenizer                                                      */

typedef struct {
    unsigned char **piece; /* token id -> bayt dizisi */
    int *len;              /* bayt sayisi (0 bayt icerebilir, strlen kullanma) */
    int vocab_size;
} Tokenizer;

static void build_tokenizer(Tokenizer *t, const char *path, int vocab_size) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "tokenizer acilamadi: %s\n", path); exit(EXIT_FAILURE); }
    int max_len;
    if (fread(&max_len, sizeof(int), 1, f) != 1) { fprintf(stderr, "tokenizer okunamadi\n"); exit(EXIT_FAILURE); }
    t->vocab_size = vocab_size;
    t->piece = malloc(vocab_size * sizeof(unsigned char *));
    t->len = malloc(vocab_size * sizeof(int));
    for (int i = 0; i < vocab_size; i++) {
        float score; int len;
        if (fread(&score, sizeof(float), 1, f) != 1 || fread(&len, sizeof(int), 1, f) != 1) {
            fprintf(stderr, "tokenizer erken bitti (token %d); vocab_size uyusmuyor mu?\n", i); exit(EXIT_FAILURE);
        }
        t->piece[i] = malloc(len + 1);
        if (len > 0 && fread(t->piece[i], 1, len, f) != (size_t)len) { fprintf(stderr, "tokenizer okunamadi\n"); exit(EXIT_FAILURE); }
        t->piece[i][len] = '\0';
        t->len[i] = len;
    }
    fclose(f);
}

static void free_tokenizer(Tokenizer *t) {
    for (int i = 0; i < t->vocab_size; i++) free(t->piece[i]);
    free(t->piece); free(t->len);
}

/* decode: yalnizca tablodan bayt kopyalama */
static void write_token(const Tokenizer *t, int id, FILE *out) {
    if (id >= 0 && id < t->vocab_size) fwrite(t->piece[id], 1, t->len[id], out);
}

/* ------------------------------------------------------------------------- */
/* Girdi token listesi: "1,2 3" gibi virgul/bosluk ayrimli                    */

static int parse_ids(const char *s, int *ids, int max_ids) {
    int n = 0;
    while (*s) {
        while (*s == ',' || *s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++;
        if (!*s) break;
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s) { fprintf(stderr, "gecersiz token listesi: %s\n", s); exit(EXIT_FAILURE); }
        if (n >= max_ids) { fprintf(stderr, "prompt cok uzun (> %d)\n", max_ids); exit(EXIT_FAILURE); }
        ids[n++] = (int)v;
        s = end;
    }
    return n;
}

static char *read_text_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "dosya acilamadi: %s\n", path); exit(EXIT_FAILURE); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc(n + 1);
    if (fread(buf, 1, n, f) != (size_t)n) { fprintf(stderr, "okuma hatasi\n"); exit(EXIT_FAILURE); }
    buf[n] = '\0'; fclose(f);
    return buf;
}

/* tum dosyayi bellege oku (mmap yerine; Windows'ta ve ESP'de ayni kod) */
static void *read_whole_file(const char *path, long *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "model acilamadi: %s\n", path); exit(EXIT_FAILURE); }
    fseek(f, 0, SEEK_END); *size = ftell(f); fseek(f, 0, SEEK_SET);
    void *buf = malloc(*size);
    if (!buf) { fprintf(stderr, "malloc(%ld) basarisiz\n", *size); exit(EXIT_FAILURE); }
    if (fread(buf, 1, *size, f) != (size_t)*size) { fprintf(stderr, "model okunamadi\n"); exit(EXIT_FAILURE); }
    fclose(f);
    return buf;
}

/* ------------------------------------------------------------------------- */
/* greedy                                                                     */

static int argmax(const float *v, int n) {
    int best = 0; float m = v[0];
    for (int i = 1; i < n; i++) if (v[i] > m) { m = v[i]; best = i; }
    return best;
}

/* duvar saati (clock() Linux+OpenMP altinda tum thread'lerin CPU zamanini verir) */
#ifdef _OPENMP
#include <omp.h>
static double time_s(void) { return omp_get_wtime(); }
#else
static double time_s(void) { return (double)clock() / CLOCKS_PER_SEC; }
#endif

/* ------------------------------------------------------------------------- */
/* CLI ve uretim dongusu. build_transformer/forward her .c dosyasinda.       */

typedef struct {
    const char *model_path, *tok_path, *ids_str, *ids_file, *logits_path, *grammar_path;
    int steps, stop_eos, eos_id;
} Args;

static void usage(const char *prog) {
    fprintf(stderr,
        "Kullanim: %s model.bin -z tokenizer.bin (-i \"id,id,...\" | -f ids.txt) [secenekler]\n"
        "  -n <int>   uretilecek token sayisi (varsayilan 64)\n"
        "  -l <path>  her uretim adiminin logit'lerini float32 olarak yaz (n x vocab)\n"
        "  -s         eos token'inda dur (varsayilan: durma, tam n token uret)\n"
        "  -e <int>   eos token id (varsayilan 2 = <|im_end|>)\n"
        "  -g <path>  grammar.bin ile kisitli cozumleme (eval/constrained.py uretir)\n", prog);
    exit(EXIT_FAILURE);
}

static Args parse_args(int argc, char **argv) {
    Args a = {0};
    a.steps = 64; a.eos_id = 2;
    if (argc < 2) usage(argv[0]);
    a.model_path = argv[1];
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-s")) { a.stop_eos = 1; continue; }
        if (i + 1 >= argc || argv[i][0] != '-') usage(argv[0]);
        char c = argv[i][1]; const char *v = argv[++i];
        if (c == 'z') a.tok_path = v;
        else if (c == 'i') a.ids_str = v;
        else if (c == 'f') a.ids_file = v;
        else if (c == 'l') a.logits_path = v;
        else if (c == 'n') a.steps = atoi(v);
        else if (c == 'e') a.eos_id = atoi(v);
        else if (c == 'g') a.grammar_path = v;
        else usage(argv[0]);
    }
    if (!a.tok_path || (!a.ids_str && !a.ids_file)) usage(argv[0]);
    return a;
}

/*
 * Ortak uretim dongusu. fwd(model, token, pos) -> logits (vocab_size).
 * Prompt token'lari sirayla islenir (prefill, KV cache dolar); son prompt
 * token'inin logit'lerinden itibaren her adimda argmax secilir.
 * Cikti (stdout, ikili mod):
 *   PROMPT_IDS: ...
 *   GEN_IDS: ...
 *   TEXT_BEGIN / <uretilen metin baytlari> / TEXT_END (ayri satirlarda)
 */
typedef float *(*forward_fn)(void *model, int token, int pos);

static void generate(void *model, forward_fn fwd, int vocab_size, int seq_len,
                     const Args *a, const Tokenizer *tok) {
    int *prompt = malloc(seq_len * sizeof(int));
    char *src = a->ids_str ? (char *)a->ids_str : read_text_file(a->ids_file);
    int n_prompt = parse_ids(src, prompt, seq_len);
    if (n_prompt < 1) { fprintf(stderr, "bos prompt\n"); exit(EXIT_FAILURE); }
    for (int i = 0; i < n_prompt; i++)
        if (prompt[i] < 0 || prompt[i] >= vocab_size) { fprintf(stderr, "id %d vocab disi\n", prompt[i]); exit(EXIT_FAILURE); }
    int steps = a->steps;
    if (n_prompt + steps - 1 > seq_len) {
        steps = seq_len - n_prompt + 1;
        fprintf(stderr, "uyari: seq_len=%d, uretim %d token'a kisaltildi\n", seq_len, steps);
    }
    if (steps < 1) { fprintf(stderr, "uretilecek token yok\n"); exit(EXIT_FAILURE); }
    FILE *lf = NULL;
    if (a->logits_path && !(lf = fopen(a->logits_path, "wb"))) { fprintf(stderr, "logit dosyasi acilamadi\n"); exit(EXIT_FAILURE); }

    int *gen = malloc(steps * sizeof(int));
    int n_gen = 0, token = prompt[0];
    /* kisitli cozumleme durumu */
    CGrammar gr; int gstate = 0; double mask_us = 0.0; int n_masked = 0;
    int *g_allowed = NULL; uint32_t *g_hash = NULL;
    if (a->grammar_path) {
        if (cg_load(&gr, a->grammar_path)) exit(EXIT_FAILURE);
        gstate = gr.start;
        g_allowed = malloc(steps * sizeof(int)); g_hash = malloc(steps * sizeof(uint32_t));
        fprintf(stderr, "gramer: %d durum, %d bayt sinifi, tablo %.1f KiB\n", gr.n_states, gr.n_classes,
                ((double)(gr.n_states + 1) * gr.n_classes * gr.elem_size + gr.n_states + 1 + 256) / 1024.0);
    }
    double t0 = time_s(), t_first = t0;
    for (int pos = 0; ; pos++) {
        float *logits = fwd(model, token, pos);
        if (pos < n_prompt - 1) { token = prompt[pos + 1]; continue; } /* prefill */
        if (n_gen == 0) t_first = time_s();
        if (lf) fwrite(logits, sizeof(float), vocab_size, lf);
        if (a->grammar_path && gstate != CG_DONE) {
            double tm = cg_now_us();
            int n_ok = cg_mask_logits(&gr, gstate, tok->piece, tok->len, vocab_size, a->eos_id,
                                      logits, &g_hash[n_masked]);
            mask_us += cg_now_us() - tm;
            g_allowed[n_masked++] = n_ok;
            if (n_ok == 0) { fprintf(stderr, "gramer: izinli token yok (durum %d)\n", gstate); break; }
        }
        token = argmax(logits, vocab_size);
        gen[n_gen++] = token;
        if (a->grammar_path && gstate != CG_DONE)
            gstate = cg_advance(&gr, gstate, token, tok->piece, tok->len, a->eos_id);
        if (n_gen >= steps) break;
        if (a->stop_eos && token == a->eos_id) break;
    }
    double t1 = time_s();
    if (lf) fclose(lf);

    printf("PROMPT_IDS:");
    for (int i = 0; i < n_prompt; i++) printf(" %d", prompt[i]);
    printf("\nGEN_IDS:");
    for (int i = 0; i < n_gen; i++) printf(" %d", gen[i]);
    if (a->grammar_path) {
        printf("\nGRAMMAR_ALLOWED:");
        for (int i = 0; i < n_masked; i++) printf(" %d", g_allowed[i]);
        printf("\nGRAMMAR_HASH:");
        for (int i = 0; i < n_masked; i++) printf(" %u", (unsigned)g_hash[i]);
    }
    printf("\nTEXT_BEGIN\n");
    for (int i = 0; i < n_gen; i++) write_token(tok, gen[i], stdout);
    printf("\nTEXT_END\n");
    fflush(stdout);
    fprintf(stderr, "prompt %d token (prefill %.2f s), uretim %d token, %.2f tok/s\n",
            n_prompt, t_first - t0, n_gen, n_gen > 1 && t1 > t_first ? (n_gen - 1) / (t1 - t_first) : 0.0);
    if (a->grammar_path) {
        fprintf(stderr, "gramer: maske %d adim, %.2f us/token (toplam %.3f ms)\n", n_masked,
                n_masked ? mask_us / n_masked : 0.0, mask_us / 1000.0);
        free(g_allowed); free(g_hash); cg_free(&gr);
    }
    free(gen); free(prompt);
    if (!a->ids_str) free(src);
}

static void set_binary_stdout(void) {
#if defined _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

#endif
