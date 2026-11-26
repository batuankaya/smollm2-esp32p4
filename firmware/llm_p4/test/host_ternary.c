/*
 * host_ternary.c - firmware'in main/llm.c + main/constrained.c kodunu PC'de calistirir;
 * komut satiri ve stdout bicimi export/c_ref/runt.exe (common.h) ile AYNI, boylece iki
 * programin ciktisi bayt bayt karsilastirilabilir (test/check_ternary_pc.py).
 *
 * Kullanim: host_ternary model.bin -z tokenizer.bin -i "id,id,..." [-n N] [-s] [-e eos]
 *                        [-g grammar.bin] [-l logits.bin] [-c copy_bytes] [-S seq_cap]
 *   -c: PSRAM kopya siniri (bayt). Verilmezse model tamponu dogrudan kullanilir (ESP'deki
 *       flash-mmap yolu); verilirse katman sinirinda kismi kopya (hibrit) yolu test edilir.
 *   -S: seq_len ust siniri (ESP'deki CONFIG_LLM_SEQ_LEN_CAP).
 *   -R 1: okuyucu yolu (ESP'deki esp_partition_read -> tam PSRAM kopyasi): model tampona
 *       isaretciyle degil LoadOpts.read geri cagirmasiyla (64 KB parcalar) okunur.
 *   -P N: sabit onek KV onbellegi: prompt'un ilk N id'si once islenir (llm_prefix_cache_build),
 *       generate_ids pos'u onekten baslatir. -W "id,..": onbellek kurulduktan sonra bu prompt'la
 *       bir isinma uretimi calistirilir (onek sonrasi KV'yi kirletir; onek bozulmamali).
 *   -K k: calisma zamani cekirdegi (0 LUT4, 1 TMAC, 2 PIE skaler referans); -F 1: PIE sinamasini
 *       zorla basarisiz say (LUT4'e dusme yolu).
 *   -V i: onek kurulduktan sonra, i. token'i 99 yapilmis ayni prompt'la isinma (onegin ICINDE ayrilir).
 *   -l: her uretim adiminin (maske ONCESI) logit'leri; runt.exe -l ile ayni bicim.
 *   -T: cekirdek sayisi (1..LLM_CORES; varsayilan derlemedeki LLM_CORES). -DLLM_CORES=2 ile
 *       derlenirse ikinci "cekirdek" bir pthread'dir (ESP'deki cekirdek 1 iscisinin karsiligi);
 *       -DLLM_HOST_THREADS=0 ile iki yari ayni is parcaciginda sirayla calisir.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../main/llm.h"
#include "../main/constrained.h"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "acilamadi: %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc(n);
    if (!b || fread(b, 1, n, f) != (size_t)n) { fprintf(stderr, "okunamadi: %s\n", path); exit(1); }
    fclose(f);
    *size = (size_t)n;
    return b;
}

// ESP'deki part_read'in karsiligi: kaynaktan parca parca kopya
typedef struct { const unsigned char *buf; size_t size; } MemSrc;
static int mem_read(void *ctx, size_t off, void *dst, size_t n) {
    const MemSrc *m = ctx;
    if (off > m->size || n > m->size - off) return -1;
    for (size_t done = 0; done < n;) {
        size_t k = n - done < 65536 ? n - done : 65536;
        memcpy((unsigned char *)dst + done, m->buf + off + done, k);
        done += k;
    }
    return 0;
}

static int parse_ids(const char *s, int *ids, int max_ids) {
    int n = 0;
    while (*s) {
        while (*s == ',' || *s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++;
        if (!*s) break;
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s || n >= max_ids) { fprintf(stderr, "gecersiz token listesi\n"); exit(1); }
        ids[n++] = (int)v;
        s = end;
    }
    return n;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc < 2) { fprintf(stderr, "kullanim: bkz. dosya basi\n"); return 1; }
    const char *model_path = argv[1], *tok_path = NULL, *ids_str = NULL, *gpath = NULL, *lpath = NULL;
    const char *warm_str = NULL;
    int prefix_n = 0, kernel = -1, diverge = -1;
    int steps = 64, stop_eos = 0, eos_id = 2, seq_cap = 0, ncores = llm_cores_max(), use_read = 0;
    long long copy_bytes = -1;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-s")) { stop_eos = 1; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "eksik arguman: %s\n", argv[i]); return 1; }
        char c = argv[i][1]; const char *v = argv[++i];
        if (c == 'z') tok_path = v;
        else if (c == 'i') ids_str = v;
        else if (c == 'n') steps = atoi(v);
        else if (c == 'e') eos_id = atoi(v);
        else if (c == 'g') gpath = v;
        else if (c == 'l') lpath = v;
        else if (c == 'c') copy_bytes = atoll(v);
        else if (c == 'S') seq_cap = atoi(v);
        else if (c == 'T') ncores = atoi(v);
        else if (c == 'R') use_read = atoi(v);
        else if (c == 'P') prefix_n = atoi(v);
        else if (c == 'K') kernel = atoi(v);
        else if (c == 'F') llm_pie_force_fail = atoi(v);
        else if (c == 'W') warm_str = v;
        else if (c == 'V') diverge = atoi(v);
        else { fprintf(stderr, "bilinmeyen secenek %s\n", argv[i - 1]); return 1; }
    }
    if (!tok_path || !ids_str) { fprintf(stderr, "-z ve -i gerekli\n"); return 1; }

    size_t msize, tsize, gsize = 0;
    void *mbuf = read_file(model_path, &msize);
    void *tbuf = read_file(tok_path, &tsize);
    Transformer t;
    LoadOpts o = { copy_bytes < 0 ? 0 : (size_t)copy_bytes, 0, seq_cap, NULL, NULL };
    MemSrc ms = { mbuf, msize };
    if (use_read) { o.copy_limit = (size_t)-1; o.read = mem_read; o.read_ctx = &ms; }
    int rc = build_transformer_ex(&t, use_read ? NULL : mbuf, msize, &o);
    if (rc) { fprintf(stderr, "model yuklenemedi (%d)\n", rc); return 2; }
    if (t.format != LLM_FMT_TERNARY) { fprintf(stderr, "v3 ternary model bekleniyor\n"); return 2; }
    llm_set_cores(ncores);
    if (kernel >= 0 && llm_set_kernel(kernel) != kernel) { fprintf(stderr, "cekirdek %d yok\n", kernel); return 2; }
    fprintf(stderr, "host_ternary: %s, cekirdek=%s, %d/%d cekirdek, seq_len=%d (dosya %d), kopya %u/%u bayt\n",
            llm_format_name(&t), llm_ternary_kernel_name(), llm_get_cores(), llm_cores_max(), t.config.seq_len,
            t.file_seq_len, (unsigned)t.copied_bytes, (unsigned)t.data_size);
    Tokenizer tok;
    if (build_tokenizer_from_buffer(&tok, tbuf, tsize, t.config.vocab_size)) { fprintf(stderr, "tokenizer\n"); return 3; }
    CGrammar g;
    void *gbuf = NULL;
    if (gpath) {
        gbuf = read_file(gpath, &gsize);
        if (cg_load_buffer(&g, gbuf, gsize)) return 4;
    }

    int *prompt = malloc(t.config.seq_len * sizeof(int));
    int n_prompt = parse_ids(ids_str, prompt, t.config.seq_len);
    int *gen = malloc((steps > 0 ? steps : 1) * sizeof(int));
    int *allowed = malloc((steps > 0 ? steps : 1) * sizeof(int));
    uint32_t *hash = malloc((steps > 0 ? steps : 1) * sizeof(uint32_t));
    GenIdsStats st;
    if (prefix_n > 0) {
        if (prefix_n > n_prompt - 1 || llm_prefix_cache_build(&t, prompt, prefix_n)) { fprintf(stderr, "onek kurulamadi\n"); return 7; }
        if (diverge >= 0 && diverge < n_prompt - 1) {
            // onegin ICINDE ayrilan isinma: ayni prompt, diverge. token 99 -> onek kisalir, KV kirlenir
            int *wp = malloc(t.config.seq_len * sizeof(int));
            memcpy(wp, prompt, n_prompt * sizeof(int));
            wp[diverge] = 99;
            GenIdsStats ws;
            if (generate_ids(&t, &tok, NULL, wp, n_prompt, steps, 0, eos_id, gen, NULL, NULL, NULL, NULL, &ws)) return 8;
            fprintf(stderr, "ayrilan isinma: onek %d, atlanan %d, kalan onek %d%c", ws.prefix_len, ws.n_skipped, t.prefix_len, 10);
            free(wp);
        }
        if (warm_str) {
            int *wp = malloc(t.config.seq_len * sizeof(int));
            int nw = parse_ids(warm_str, wp, t.config.seq_len);
            GenIdsStats ws;
            if (generate_ids(&t, &tok, NULL, wp, nw, steps, 0, eos_id, gen, NULL, NULL, NULL, NULL, &ws)) return 8;
            fprintf(stderr, "isinma: %d token, onek %d, atlanan %d\n", nw, ws.prefix_len, ws.n_skipped);
            free(wp);
        }
    }
    if (generate_ids(&t, &tok, gpath ? &g : NULL, prompt, n_prompt, steps, stop_eos, eos_id, gen, allowed, hash,
                     NULL, NULL, &st)) return 5;

    printf("PROMPT_IDS:");
    for (int i = 0; i < n_prompt; i++) printf(" %d", prompt[i]);
    printf("\nGEN_IDS:");
    for (int i = 0; i < st.n_gen; i++) printf(" %d", gen[i]);
    if (gpath) {
        printf("\nGRAMMAR_ALLOWED:");
        for (int i = 0; i < st.n_masked; i++) printf(" %d", allowed[i]);
        printf("\nGRAMMAR_HASH:");
        for (int i = 0; i < st.n_masked; i++) printf(" %u", (unsigned)hash[i]);
    }
    printf("\nTEXT_BEGIN\n");
    for (int i = 0; i < st.n_gen; i++) { int len; const char *pc = decode_bytes(&tok, gen[i], &len); fwrite(pc, 1, len, stdout); }
    printf("\nTEXT_END\n");
    fflush(stdout);
    fprintf(stderr, "cekirdek=%s pie_durum=%d\n", llm_ternary_kernel_name(), llm_pie_status());
    fprintf(stderr, "onek onbellegi: uzunluk %d, atlanan %d\n", st.prefix_len, st.n_skipped);
    fprintf(stderr, "prompt %d token (prefill %.2f s), uretim %d token, %.2f tok/s; bolunebilir %.1f ms, "
            "bekleme %.1f ms, cekirdek1 %.1f ms, %u is\n", n_prompt, st.t_prefill_us / 1e6, st.n_gen, st.tok_per_s,
            st.t_par_us / 1e3, st.t_wait_us / 1e3, st.t_core1_us / 1e3, (unsigned)st.n_dispatch);

    if (lpath) {
        // maske ONCESI logit'ler: ayni token dizisi uzerinden forward'i yeniden calistir
        // (KV cache her pozisyonda uzerine yazilir; sonuc ilk calistirmayla ayni olmali).
        FILE *lf = fopen(lpath, "wb");
        if (!lf) return 6;
        // onek onbellekliyse pos < n_skipped'in KV'si onbellekten gelir (yeniden hesaplanmaz)
        int token = prompt[st.n_skipped];
        for (int pos = st.n_skipped; pos < n_prompt - 1 + st.n_gen; pos++) {
            float *lg = forward(&t, token, pos);
            if (pos >= n_prompt - 1) fwrite(lg, sizeof(float), t.config.vocab_size, lf);
            token = pos + 1 < n_prompt ? prompt[pos + 1] : gen[pos + 1 - n_prompt];
        }
        fclose(lf);
    }
    if (gpath) { cg_free(&g); free(gbuf); }
    free(prompt); free(gen); free(allowed); free(hash);
    free_tokenizer(&tok);
    free_transformer(&t);
    free(tbuf); free(mbuf);
    return 0;
}
