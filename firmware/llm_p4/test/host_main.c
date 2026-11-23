/*
 * host_main.c - ESP portunu (main/llm.c) PC'de calistirir. Kart gelmeden once portun
 * orijinal run.c ile ayni token'lari urettigini dogrulamak icin.
 *
 * Kullanim: host_llm <model.bin> <tokenizer.bin> <prompt> <steps>
 */
#include <stdio.h>
#include <stdlib.h>
#include "../main/llm.h"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static void print_cb(int token, const char *piece, void *user) {
    (void)token; (void)user;
    if (is_safe_piece(piece)) fputs(piece, stdout);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "kullanim: %s model.bin tok.bin prompt steps\n", argv[0]); return 1; }
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    Transformer t;
    Tokenizer tok;
    Sampler s;
    if (build_transformer_from_file(&t, argv[1]) != 0) return 2;
    if (build_tokenizer_from_file(&tok, argv[2], t.config.vocab_size) != 0) return 3;
    if (build_sampler(&s, t.config.vocab_size, 0.0f, 0.9f, 42) != 0) return 4;
    int steps = atoi(argv[4]);
    if (steps <= 0 || steps > t.config.seq_len) steps = t.config.seq_len;
    int *tokens = malloc((steps + 1) * sizeof(int));
    GenStats st;
    printf("LLM_TEXT_BEGIN\n");
    if (generate(&t, &tok, &s, argv[3], steps, tokens, steps + 1, print_cb, NULL, &st) != 0) return 5;
    printf("\nLLM_TEXT_END\n");
    printf("LLM_TOKENS:");
    for (int i = 0; i < st.n_tokens; i++) printf(" %d", tokens[i]);
    printf("\n");
    fprintf(stderr, "host tok/s: %.1f\n", st.tok_per_s);
    free(tokens);
    free_sampler(&s);
    free_tokenizer(&tok);
    free_transformer(&t);
    return 0;
}
