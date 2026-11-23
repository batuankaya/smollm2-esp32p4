/*
 * pc_ref.c - PC referansi: ORIJINAL llama2.c run.c'yi (degistirmeden) #include eder ve
 * greedy uretimin token ID'lerini ESP firmware'i ile ayni bicimde yazar.
 *
 * run.c: https://github.com/karpathy/llama2.c (MIT, (c) 2023 Andrej Karpathy)
 * Uretim dongusu run.c'deki generate() ile birebir aynidir; tek fark her token'in
 * ID'sinin de kaydedilmesidir (orijinal generate() sadece metni basar).
 *
 * Kullanim: pc_ref <model.bin> <tokenizer.bin> <prompt> <steps>
 */
#define main llama2c_original_main
#include "../third_party/llama2c/run.c"
#undef main

#ifdef _WIN32
#include <io.h>
#endif

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "kullanim: %s model.bin tok.bin prompt steps\n", argv[0]); return 1; }
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY); // \n -> \r\n donusumu olmasin
#endif
    char *prompt = argv[3];
    int steps = atoi(argv[4]);

    Transformer transformer;
    build_transformer(&transformer, argv[1]);
    if (steps <= 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len;
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, argv[2], transformer.config.vocab_size);
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, 0.0f, 0.9f, 42); // temperature 0 = greedy

    int num_prompt_tokens = 0;
    int *prompt_tokens = (int *)malloc((strlen(prompt) + 3) * sizeof(int));
    encode(&tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);

    int *seq = malloc((steps + 1) * sizeof(int));
    int n_seq = 0;
    int token = prompt_tokens[0], next, pos = 0;
    seq[n_seq++] = token;
    printf("LLM_TEXT_BEGIN\n");
    while (pos < steps) {
        float *logits = forward(&transformer, token, pos);
        if (pos < num_prompt_tokens - 1) next = prompt_tokens[pos + 1];
        else next = sample(&sampler, logits);
        pos++;
        if (next == 1) break;
        seq[n_seq++] = next;
        safe_printf(decode(&tokenizer, token, next));
        token = next;
    }
    printf("\nLLM_TEXT_END\n");
    printf("LLM_TOKENS:");
    for (int i = 0; i < n_seq; i++) printf(" %d", seq[i]);
    printf("\n");

    free(seq);
    free(prompt_tokens);
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}
