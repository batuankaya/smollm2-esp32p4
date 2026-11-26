/*
 * app_main.c - ESP32-P4 uzerinde llama2.c tabanli cikarim (v0 fp32 ve v3 ternary).
 *
 * Akis: model+tokenizer yukle (flash'a gomulu, microSD ya da flash "model" bolumu) ->
 * agirliklari PSRAM'e yerlestir -> uret -> metni, token ID listesini ve tok/s'yi yaz.
 * Model formati dosya basligindan secilir (llm.c build_transformer_ex).
 *
 * Ternary (flash bolumu modu): imaja gomulu prompt id dosyasindaki her prompt icin
 * "plain" (greedy) ve "grammar" (JSON grameriyle kisitli) uretim; her biri icin
 *   LLM_CASE: <i> <plain|grammar>  ve ardindan asagidaki satirlar.
 *
 * Interaktif mod (CONFIG_LLM_APP_MODE_INTERACTIVE): bkz. app_interactive.c (konsol/WiFi/HTTP).
 *
 * Seri cikti bicimi (test/compare_tokens.py bunu okur):
 *   LLM_TOKENS: 1 403 407 ...        <- BOS dahil tum token dizisi
 *   LLM_STATS: tok_per_s=... ...      (+ cores=N ve pozisyon basi sure dagilimi, ms)
 *   LLM_BENCH: ...                    <- (CONFIG_LLM_CORE_BENCH) 1 ve 2 cekirdek hiz karsilastirmasi
 *   LLM_TEXT_BEGIN / LLM_TEXT_END     <- arasinda uretilen metin
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_chip_info.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "soc/soc_caps.h"
#include "esp_private/esp_clk.h"
#include "esp_memory_utils.h"

#include "llm.h"
#include "constrained.h"
#include "app_interactive.h"

#include <inttypes.h>
#if CONFIG_LLM_MODEL_SOURCE_PARTITION
#include "esp_partition.h"
#include "esp_flash.h"
#endif

#if CONFIG_LLM_MODEL_SOURCE_SDCARD
#include "driver/sdmmc_host.h"
#include "esp_vfs_fat.h"
#include "sd_pwr_ctrl_by_on_chip_ldo.h"
#include "sdmmc_cmd.h"
#endif

static const char *TAG = "llm";

#if CONFIG_LLM_MODEL_SOURCE_EMBEDDED
// main/CMakeLists.txt EMBED_FILES ile models/ altindaki dosyalari imaja gomer.
// Sembol adlari dosya adindan turetilir; CMake bunlari sabit adlara esler (bkz. embed_aliases).
extern const uint8_t llm_model_start[] asm("_binary_llm_model_bin_start");
extern const uint8_t llm_model_end[] asm("_binary_llm_model_bin_end");
extern const uint8_t llm_tok_start[] asm("_binary_llm_tok_bin_start");
extern const uint8_t llm_tok_end[] asm("_binary_llm_tok_bin_end");
#endif

#if CONFIG_LLM_MODEL_SOURCE_PARTITION
extern const uint8_t llm_tok_start[] asm("_binary_llm_tok_bin_start");
extern const uint8_t llm_tok_end[] asm("_binary_llm_tok_bin_end");
extern const char llm_prompts_start[] asm("_binary_llm_prompts_txt_start"); // EMBED_TXTFILES: '\0' ile biter
#if CONFIG_LLM_GRAMMAR
extern const uint8_t llm_grammar_start[] asm("_binary_llm_grammar_bin_start");
extern const uint8_t llm_grammar_end[] asm("_binary_llm_grammar_bin_end");
#endif
#endif

static void print_mem(const char *when) {
    ESP_LOGI(TAG, "[%s] bos bellek: dahili=%u KB, PSRAM=%u KB (en buyuk PSRAM blogu %u KB)", when,
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024),
             (unsigned)(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) / 1024));
}

static void stream_cb(int token, const char *piece, void *user) {
    (void)token; (void)user;
    if (is_safe_piece(piece)) { fputs(piece, stdout); fflush(stdout); }
}

#if CONFIG_LLM_MODEL_SOURCE_SDCARD
static esp_err_t mount_sdcard(sdmmc_card_t **out_card) {
    esp_vfs_fat_sdmmc_mount_config_t mount_config = {
        .format_if_mount_failed = false, // ASLA formatlama: model dosyalari silinmesin
        .max_files = 4,
        .allocation_unit_size = 16 * 1024,
    };
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    // Slot 0 (IOMUX pinleri 39-44). Slot 1, Waveshare kartinda ESP32-C6 Wi-Fi
    // yardimci islemcisine (SDIO, esp_hosted) ayrildigi icin bilerek kullanilmiyor.
    host.slot = SDMMC_HOST_SLOT_0;
    host.max_freq_khz = CONFIG_LLM_SD_FREQ_KHZ;

#if CONFIG_LLM_SD_PWR_LDO
    sd_pwr_ctrl_ldo_config_t ldo_config = { .ldo_chan_id = CONFIG_LLM_SD_PWR_LDO_CHAN };
    sd_pwr_ctrl_handle_t pwr_ctrl_handle = NULL;
    esp_err_t lr = sd_pwr_ctrl_new_on_chip_ldo(&ldo_config, &pwr_ctrl_handle);
    if (lr != ESP_OK) { ESP_LOGE(TAG, "SD LDO baslatilamadi: %s", esp_err_to_name(lr)); return lr; }
    host.pwr_ctrl_handle = pwr_ctrl_handle;
#endif

    sdmmc_slot_config_t slot_config = SDMMC_SLOT_CONFIG_DEFAULT();
#if CONFIG_LLM_SD_BUS_WIDTH_4
    slot_config.width = 4;
#else
    slot_config.width = 1;
#endif
    slot_config.clk = CONFIG_LLM_SD_PIN_CLK;
    slot_config.cmd = CONFIG_LLM_SD_PIN_CMD;
    slot_config.d0 = CONFIG_LLM_SD_PIN_D0;
    slot_config.d1 = CONFIG_LLM_SD_PIN_D1;
    slot_config.d2 = CONFIG_LLM_SD_PIN_D2;
    slot_config.d3 = CONFIG_LLM_SD_PIN_D3;
    slot_config.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;

    esp_err_t ret = esp_vfs_fat_sdmmc_mount(CONFIG_LLM_SD_MOUNT_POINT, &host, &slot_config, &mount_config, out_card);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "SD kart baglanamadi: %s", esp_err_to_name(ret));
        return ret;
    }
    sdmmc_card_print_info(stdout, *out_card);
    return ESP_OK;
}
#endif

#if CONFIG_LLM_MODEL_SOURCE_PARTITION
#define MMAP_24BIT_MAX 0x1000000u  // 24-bit flash MMU eslemesinin ust siniri (16 MB)

// LoadOpts.read: bolumden parca parca oku (esp_partition_read 32 MB flash'ta 4 bayt adresleme
// kullanir; hedef PSRAM olabilir, gerekirse IDF ara tampon kullanir).
static int part_read(void *ctx, size_t off, void *dst, size_t n) {
    const esp_partition_t *part = ctx;
    const size_t chunk = 256 * 1024;
    size_t done = 0, next_log = 4u << 20;
    while (done < n) {
        size_t k = n - done < chunk ? n - done : chunk;
        esp_err_t e = esp_partition_read(part, off + done, (uint8_t *)dst + done, k);
        if (e != ESP_OK) {
            ESP_LOGE(TAG, "esp_partition_read @%u: %s", (unsigned)(off + done), esp_err_to_name(e));
            return -1;
        }
        done += k;
        if (n > (8u << 20) && done >= next_log) {
            ESP_LOGI(TAG, "model okunuyor: %u / %u MB", (unsigned)(done >> 20), (unsigned)(n >> 20));
            next_log += 4u << 20;
        }
    }
    return 0;
}

// Algilanan flash boyutunu yazar; bolum tablosunun sonu flash'tan buyukse hata.
static int check_flash_size(void) {
    uint32_t fsz = 0;
    if (esp_flash_get_size(NULL, &fsz) != ESP_OK) { ESP_LOGE(TAG, "flash boyutu okunamadi"); return -1; }
    uint32_t end = 0;
    esp_partition_iterator_t it = esp_partition_find(ESP_PARTITION_TYPE_ANY, ESP_PARTITION_SUBTYPE_ANY, NULL);
    for (; it; it = esp_partition_next(it)) {
        const esp_partition_t *p = esp_partition_get(it);
        if (p->address + p->size > end) end = p->address + p->size;
    }
    esp_partition_iterator_release(it);
    ESP_LOGI(TAG, "flash: algilanan %" PRIu32 " MB, bolum tablosu sonu 0x%" PRIx32 " (%" PRIu32 " MB)",
             fsz >> 20, end, end >> 20);
    if (end > fsz) {
        ESP_LOGE(TAG, "bolum tablosu (0x%" PRIx32 ") algilanan flash'tan (%" PRIu32 " bayt) buyuk: 32 MB flash bekleniyor",
                 end, fsz);
        return -1;
    }
    return 0;
}
#endif

static int load_model(Transformer *t, Tokenizer *tok) {
    int64_t t0 = esp_timer_get_time();
    int rc;
#if CONFIG_LLM_MODEL_SOURCE_PARTITION
    if (check_flash_size() != 0) return -102;
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY,
                                                           CONFIG_LLM_PART_LABEL);
    if (!part) { ESP_LOGE(TAG, "'%s' bolumu yok (partitions.csv)", CONFIG_LLM_PART_LABEL); return -100; }
    ESP_LOGI(TAG, "model bolumu '%s' @0x%" PRIx32 " (%" PRIu32 " bayt)", part->label, part->address, part->size);
#if CONFIG_LLM_PART_COPY_TO_PSRAM
    // Model bolumu 0x210000'dan 32 MB'a uzanir; 16 MB ustu 24-bit MMU eslemesiyle (esp_partition_mmap)
    // okunamaz (IDF: CONFIG_BOOTLOADER_CACHE_32BIT_ADDR_QUAD_FLASH deneysel). Bu yuzden model
    // esp_partition_read ile (4 bayt adresleme, 32 MB'in tamami) parca parca PSRAM'e okunur.
    LoadOpts lo = {
        .copy_limit = (size_t)-1,
        .copy_reserve = (size_t)CONFIG_LLM_PSRAM_RESERVE_KB * 1024
#if CONFIG_LLM_APP_MODE_INTERACTIVE
                        + (size_t)CONFIG_LLM_NET_PSRAM_RESERVE_KB * 1024 // WiFi/esp_hosted/HTTP
#endif
        ,
        .seq_len_cap = CONFIG_LLM_SEQ_LEN_CAP,
        .read = part_read,
        .read_ctx = (void *)part,
    };
    rc = build_transformer_ex(t, NULL, part->size, &lo);
    if (rc != 0) {
        ESP_LOGE(TAG, "model yuklenemedi (%d). Model bolumu yazildi mi? idf.py -p COMx model-flash", rc);
        return rc;
    }
#else
    // Kopyasiz (XIP) yol: yalnizca bolumun 16 MB altinda kalan kismi eslenebilir.
    if (part->address >= MMAP_24BIT_MAX) { ESP_LOGE(TAG, "model bolumu 16 MB ustunde: mmap yok"); return -101; }
    size_t map_size = part->size;
    if (part->address + map_size > MMAP_24BIT_MAX) map_size = MMAP_24BIT_MAX - part->address;
    const void *map = NULL;
    esp_partition_mmap_handle_t mh;
    esp_err_t me = esp_partition_mmap(part, 0, map_size, ESP_PARTITION_MMAP_DATA, &map, &mh);
    if (me != ESP_OK) { ESP_LOGE(TAG, "esp_partition_mmap: %s", esp_err_to_name(me)); return -101; }
    LoadOpts lo = { .copy_limit = 0, .copy_reserve = 0, .seq_len_cap = CONFIG_LLM_SEQ_LEN_CAP };
    rc = build_transformer_ex(t, map, map_size, &lo);
    if (rc != 0) {
        ESP_LOGE(TAG, "model yuklenemedi (%d). Kopyasiz modda model bolumun ilk %u baytina (16 MB siniri) "
                 "sigmali; buyuk modeller icin LLM_PART_COPY_TO_PSRAM=y", rc, (unsigned)map_size);
        esp_partition_munmap(mh);
        return rc;
    }
#endif
    size_t tsize = (size_t)(llm_tok_end - llm_tok_start);
    ESP_LOGI(TAG, "gomulu tokenizer: %s (%u bayt)", CONFIG_LLM_PART_TOKENIZER_NAME, (unsigned)tsize);
    rc = build_tokenizer_from_buffer(tok, llm_tok_start, tsize, t->config.vocab_size);
#elif CONFIG_LLM_MODEL_SOURCE_EMBEDDED
    size_t msize = (size_t)(llm_model_end - llm_model_start);
    size_t tsize = (size_t)(llm_tok_end - llm_tok_start);
    ESP_LOGI(TAG, "gomulu model: %s (%u bayt), tokenizer: %s (%u bayt)", CONFIG_LLM_EMBED_MODEL_NAME,
             (unsigned)msize, CONFIG_LLM_EMBED_TOKENIZER_NAME, (unsigned)tsize);
#if CONFIG_LLM_EMBED_COPY_TO_PSRAM
    rc = build_transformer_from_buffer(t, llm_model_start, msize, 1);
#else
    rc = build_transformer_from_buffer(t, llm_model_start, msize, 0);
#endif
    if (rc != 0) { ESP_LOGE(TAG, "model yuklenemedi (%d)", rc); return rc; }
    rc = build_tokenizer_from_buffer(tok, llm_tok_start, tsize, t->config.vocab_size);
#else
    static sdmmc_card_t *card = NULL;
    if (mount_sdcard(&card) != ESP_OK) return -100;
    ESP_LOGI(TAG, "SD'den okunuyor: %s", CONFIG_LLM_SD_MODEL_PATH);
    rc = build_transformer_from_file(t, CONFIG_LLM_SD_MODEL_PATH);
    if (rc != 0) { ESP_LOGE(TAG, "model yuklenemedi (%d)", rc); return rc; }
    rc = build_tokenizer_from_file(tok, CONFIG_LLM_SD_TOKENIZER_PATH, t->config.vocab_size);
#endif
    if (rc != 0) {
        ESP_LOGE(TAG, "tokenizer yuklenemedi (%d%s)", rc, rc == -3 || rc == -4 ? ": giris sayisi model vocab'i ile uyusmuyor" : "");
        free_transformer(t);
        return rc;
    }
    int64_t t1 = esp_timer_get_time();
    const Config *c = &t->config;
    ESP_LOGI(TAG, "model: %s dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d (dosya %d)",
             llm_format_name(t), c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads, c->vocab_size,
             c->seq_len, t->file_seq_len);
    ESP_LOGI(TAG, "yukleme suresi: %.1f ms; agirliklar: %u / %u bayt PSRAM'de, kalan %u bayt kaynakta",
             (t1 - t0) / 1000.0, (unsigned)t->copied_bytes, (unsigned)t->data_size,
             (unsigned)(t->data_size - t->copied_bytes));
    if (t->format == LLM_FMT_TERNARY)
        ESP_LOGI(TAG, "ternary cekirdek: %s, TMAC tablosu %s, %d/%d CPU cekirdegi", llm_ternary_kernel_name(),
                 t->state.tmac ? (esp_ptr_external_ram(t->state.tmac) ? "PSRAM'de" : "dahili RAM'de") : "-",
                 llm_get_cores(), llm_cores_max());
    ESP_LOGI(TAG, "KV cache %s", esp_ptr_external_ram(t->state.key_cache) ? "PSRAM'de" : "dahili RAM'de");
    return 0;
}

#if CONFIG_LLM_MODEL_SOURCE_PARTITION
// Prompt dosyasindan bir satir ("id,id,..."; '#' ile baslayan satirlar yorum). Donus: id sayisi
// (yorum/bos satirda 0); *pp bir sonraki satira ilerler.
static int next_prompt(const char **pp, int *prompt, int cap) {
    const char *p = *pp;
    int n = 0;
    int comment = (*p == '#');
    while (*p && *p != '\n') {
        if (!comment && *p >= '0' && *p <= '9') {
            char *end;
            long v = strtol(p, &end, 10);
            if (n < cap) prompt[n++] = (int)v;
            p = end;
        } else {
            p++;
        }
    }
    if (*p == '\n') p++;
    *pp = p;
    return comment ? 0 : n;
}

// Pozisyon (forward) basina sure dagilimi: toplam, bolunebilir kisim (matvec/TMAC/attention/
// siniflandirici; 2 cekirdekte cekirdek 0'in gordugu duvar saati), seri kisim (rmsnorm, RoPE,
// aktivasyon nicemleme, SwiGLU, gramer haric), cekirdek 0'in cekirdek 1'i bekledigi sure ve
// cekirdek 1'in calisma suresi.
static void print_split(const GenIdsStats *st, int npos) {
    double d = npos > 0 ? 1000.0 * npos : 1.0;
    printf(" cores=%d fwd_ms_per_pos=%.3f par_ms_per_pos=%.3f serial_ms_per_pos=%.3f wait_ms_per_pos=%.3f "
           "core1_ms_per_pos=%.3f dispatch_per_pos=%.1f",
           st->cores, st->t_forward_us / d, st->t_par_us / d, (st->t_forward_us - st->t_par_us) / d,
           st->t_wait_us / d, st->t_core1_us / d, npos > 0 ? (double)st->n_dispatch / npos : 0.0);
}

#if CONFIG_LLM_PREFIX_CACHE
// Prompt dosyasindaki tum prompt'larin ortak basi (sohbet sablonu oneki) bir kez islenir.
static void build_suite_prefix(Transformer *t, int *prompt, int *tmp) {
    const char *p = llm_prompts_start;
    int cap = t->config.seq_len, n_pre = -1, n = 0;
    while (*p) {
        n = next_prompt(&p, tmp, cap);
        if (n == 0) continue;
        if (n_pre < 0) { memcpy(prompt, tmp, n * sizeof(int)); n_pre = n; }
        else n_pre = llm_common_prefix(prompt, n_pre, tmp, n);
    }
    if (n_pre > 0) n_pre = n_pre < cap - 1 ? n_pre : cap - 1;
    int64_t t0 = llm_time_us();
    int rc = n_pre > 0 ? llm_prefix_cache_build(t, prompt, n_pre) : 0;
    printf("LLM_PREFIX: len=%d build_ms=%.1f rc=%d\n", rc == 0 && n_pre > 0 ? n_pre : 0,
           (llm_time_us() - t0) / 1000.0, rc);
    fflush(stdout);
}
#endif

#if CONFIG_LLM_CORE_BENCH
// Ilk prompt'la 1 ve 2 cekirdek (ve CONFIG_LLM_KERNEL_COMPARE ise her matvec cekirdegi): tok/s,
// hizlanma, token'lar ayni mi. LLM_TOKENS YAZMAZ.
static void run_core_bench(Transformer *t, Tokenizer *tok, int *prompt, int *gen) {
    const char *p = llm_prompts_start;
    int n = 0;
    while (*p && n == 0) n = next_prompt(&p, prompt, t->config.seq_len);
    int steps = CONFIG_LLM_CORE_BENCH_TOKENS;
    if (n == 0 || steps > CONFIG_LLM_MAX_NEW) { ESP_LOGW(TAG, "bench atlandi"); return; }
    static int ref[CONFIG_LLM_CORE_BENCH_TOKENS];
    int n_ref = 0, have_ref = 0, all_same = 1;
    int kdef = llm_get_kernel();
    int klist[3] = {kdef, -1, -1}, nk = 1;
#if CONFIG_LLM_KERNEL_COMPARE
    for (int k = 0; k < 3; k++)
        if (k != kdef && llm_kernel_available(k) && k != 0) klist[nk++] = k; // LUT4 (yavas referans) bench disi
#endif
    double tps_k[3] = {0};
    for (int ki = 0; ki < nk; ki++) {
        llm_set_kernel(klist[ki]);
        double tps[3] = {0};
        int same = 1;
        for (int c = 1; c <= 2; c++) {
            llm_set_cores(c);
            GenIdsStats st;
            if (generate_ids(t, tok, NULL, prompt, n, steps, 0, CONFIG_LLM_EOS_ID, gen, NULL, NULL, NULL, NULL, &st))
                break;
            tps[c] = st.tok_per_s;
            if (!have_ref) { memcpy(ref, gen, st.n_gen * sizeof(int)); n_ref = st.n_gen; have_ref = 1; }
            else if (st.n_gen != n_ref || memcmp(ref, gen, st.n_gen * sizeof(int)) != 0) same = 0;
            printf("LLM_BENCH: kernel=%s tok_per_s=%.3f n_prompt=%d n_gen=%d prefill_ms=%.3f gen_ms=%.3f",
                   llm_ternary_kernel_name(), st.tok_per_s, n, st.n_gen, st.t_prefill_us / 1000.0, st.t_gen_us / 1000.0);
            print_split(&st, n - 1 + st.n_gen - st.n_skipped);
            printf("\n");
        }
        if (!same) all_same = 0;
        tps_k[klist[ki]] = tps[2];
        printf("LLM_BENCH_RESULT: kernel=%s speedup=%.3f tokens_identical=%d pie_status=%d\n", llm_ternary_kernel_name(),
               tps[1] > 0 ? tps[2] / tps[1] : 0.0, same, llm_pie_status());
    }
    llm_set_kernel(kdef);
    llm_set_cores(CONFIG_LLM_CORES);
    if (nk > 1)
        printf("LLM_BENCH_KERNELS: tmac_tok_per_s=%.3f pie_tok_per_s=%.3f pie_vs_tmac=%.3f tokens_identical=%d pie_status=%d\n",
               tps_k[1], tps_k[2], tps_k[1] > 0 ? tps_k[2] / tps_k[1] : 0.0, all_same, llm_pie_status());
    fflush(stdout);
}
#endif

// Gomulu prompt id dosyasindaki her prompt icin plain (+ grammar) uretim.
// (interaktif modda cagrilmaz; derleme yine de kontrol etsin diye kod korunur)
__attribute__((unused)) static void run_prompt_suite(Transformer *t, Tokenizer *tok) {
    const CGrammar *gp = NULL;
#if CONFIG_LLM_GRAMMAR
    static CGrammar g;
    if (cg_load_buffer(&g, llm_grammar_start, (size_t)(llm_grammar_end - llm_grammar_start)) != 0) {
        ESP_LOGE(TAG, "gramer yuklenemedi");
        return;
    }
    ESP_LOGI(TAG, "gramer: %d durum, %d sinif (%s)", g.n_states, g.n_classes, CONFIG_LLM_GRAMMAR_NAME);
    gp = &g;
#endif
    int max_new = CONFIG_LLM_MAX_NEW, eos = CONFIG_LLM_EOS_ID;
    int *prompt = malloc(t->config.seq_len * sizeof(int));
    int *gen = malloc((max_new > 0 ? max_new : 1) * sizeof(int));
    if (!prompt || !gen) { ESP_LOGE(TAG, "bellek yok"); free(prompt); free(gen); return; }
#if CONFIG_LLM_PREFIX_CACHE
    {
        int *tmp = malloc(t->config.seq_len * sizeof(int));
        if (tmp) build_suite_prefix(t, prompt, tmp);
        free(tmp);
    }
#endif
#if CONFIG_LLM_CORE_BENCH
    run_core_bench(t, tok, prompt, gen);
#endif
    printf("\nLLM_SUITE: prompts=%s max_new=%d eos=%d stop_eos=1 grammar=%s seq_len=%d kernel=%s cores=%d\n",
           CONFIG_LLM_PART_PROMPTS_NAME, max_new, eos, gp ? "on" : "off", t->config.seq_len,
           llm_ternary_kernel_name(), llm_get_cores());
    const char *p = llm_prompts_start;
    int idx = 0;
    double sum_tps = 0.0;
    int n_tps = 0;
    while (*p && (CONFIG_LLM_PROMPT_LIMIT <= 0 || idx < CONFIG_LLM_PROMPT_LIMIT)) {
        int n = next_prompt(&p, prompt, t->config.seq_len);
        if (n == 0) continue;
        for (int mode = 0; mode < (gp ? 2 : 1); mode++) {
            GenIdsStats st;
            printf("\nLLM_CASE: %d %s\n", idx, mode ? "grammar" : "plain");
            int rc = generate_ids(t, tok, mode ? gp : NULL, prompt, n, max_new, 1, eos, gen, NULL, NULL,
                                  NULL, NULL, &st);
            if (rc != 0) { ESP_LOGE(TAG, "generate_ids hata %d", rc); continue; }
            printf("LLM_TEXT_BEGIN\n");
            for (int i = 0; i < st.n_gen; i++) {
                int len;
                const char *pc = decode_bytes(tok, gen[i], &len);
                fwrite(pc, 1, len, stdout);
            }
            printf("\nLLM_TEXT_END\n");
            printf("LLM_TOKENS:");
            for (int i = 0; i < n; i++) printf(" %d", prompt[i]);
            for (int i = 0; i < st.n_gen; i++) printf(" %d", gen[i]);
            printf("\n");
            printf("LLM_STATS: tok_per_s=%.3f n_tokens=%d n_prompt=%d pos=%d forward_ms=%.3f wall_ms=%.3f "
                   "prefill_ms=%.3f prefix_len=%d skipped=%d mask_us_per_tok=%.1f",
                   st.tok_per_s, n + st.n_gen, n, n - 1 + st.n_gen, st.t_forward_us / 1000.0,
                   (st.t_prefill_us + st.t_gen_us) / 1000.0, st.t_prefill_us / 1000.0,
                   st.prefix_len, st.n_skipped, st.n_masked ? st.mask_us / st.n_masked : 0.0);
            print_split(&st, n - 1 + st.n_gen - st.n_skipped);
            printf("\n");
            fflush(stdout);
            if (st.tok_per_s > 0) { sum_tps += st.tok_per_s; n_tps++; }
        }
        idx++;
    }
    printf("LLM_SUITE_END: prompts=%d mean_tok_per_s=%.3f cores=%d\n", idx, n_tps ? sum_tps / n_tps : 0.0,
           llm_get_cores());
    free(prompt);
    free(gen);
#if CONFIG_LLM_GRAMMAR
    cg_free(&g);
#endif
}
#endif

static void llm_task(void *arg) {
    (void)arg;
    esp_chip_info_t info;
    esp_chip_info(&info);
    ESP_LOGI(TAG, "cip: %s rev v%d.%d, %d cekirdek, CPU %d MHz", CONFIG_IDF_TARGET,
             info.revision / 100, info.revision % 100, info.cores, esp_clk_cpu_freq() / 1000000);
    print_mem("baslangic");

    static Transformer transformer;
    static Tokenizer tokenizer;
    static Sampler sampler;
#if CONFIG_LLM_APP_MODE_INTERACTIVE
    // Ag once: esp_hosted/LWIP dahili RAM'i alir; model kopyasi PSRAM'de ag rezervi birakir.
    app_interactive_net_start();
    print_mem("ag baslatildi");
#endif
    if (load_model(&transformer, &tokenizer) != 0) goto done;
    print_mem("model yuklendi");

    if (transformer.format == LLM_FMT_TERNARY) {
#if CONFIG_LLM_APP_MODE_INTERACTIVE
        app_interactive_run(&transformer, &tokenizer);
#elif CONFIG_LLM_MODEL_SOURCE_PARTITION
        run_prompt_suite(&transformer, &tokenizer);
        print_mem("bitti");
#else
        // byte-level BPE icin encode yok; prompt id'leri yalnizca flash bolumu modunda gomulu
        ESP_LOGE(TAG, "ternary model: CONFIG_LLM_MODEL_SOURCE_PARTITION modunda calistirin");
#endif
        goto done;
    }

    float temperature = strtof(CONFIG_LLM_TEMPERATURE, NULL);
    float topp = strtof(CONFIG_LLM_TOPP, NULL);
    int steps = CONFIG_LLM_STEPS;
    if (steps <= 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len;
    if (build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, CONFIG_LLM_SEED) != 0) goto done;

    int *tokens = malloc((steps + 1) * sizeof(int));
    if (!tokens) goto done;

    for (int run = 0; run < CONFIG_LLM_RUNS; run++) {
        sampler.rng_state = CONFIG_LLM_SEED;
        GenStats st;
        printf("\nLLM_RUN: %d prompt=\"%s\" steps=%d temperature=%s topp=%s\n", run, CONFIG_LLM_PROMPT, steps,
               CONFIG_LLM_TEMPERATURE, CONFIG_LLM_TOPP);
#if CONFIG_LLM_STREAM_OUTPUT
        printf("LLM_TEXT_BEGIN\n");
        int rc = generate(&transformer, &tokenizer, &sampler, CONFIG_LLM_PROMPT, steps, tokens, steps + 1,
                          stream_cb, NULL, &st);
        printf("\nLLM_TEXT_END\n");
#else
        int rc = generate(&transformer, &tokenizer, &sampler, CONFIG_LLM_PROMPT, steps, tokens, steps + 1,
                          NULL, NULL, &st);
        // metni sonradan, olcum disinda yaz
        printf("LLM_TEXT_BEGIN\n");
        for (int i = 1; i < st.n_tokens; i++) stream_cb(tokens[i], decode(&tokenizer, tokens[i - 1], tokens[i]), NULL);
        printf("\nLLM_TEXT_END\n");
#endif
        if (rc != 0) { ESP_LOGE(TAG, "generate hata: %d", rc); break; }

        printf("LLM_TOKENS:");
        for (int i = 0; i < st.n_tokens; i++) printf(" %d", tokens[i]);
        printf("\n");
        printf("LLM_STATS: tok_per_s=%.3f n_tokens=%d n_prompt=%d pos=%d forward_ms=%.3f wall_ms=%.3f\n",
               st.tok_per_s, st.n_tokens, st.n_prompt_tokens, st.pos, st.t_forward_us / 1000.0,
               (st.t_end_us - st.t_start_us) / 1000.0);
        fflush(stdout);
    }
    free(tokens);
    free_sampler(&sampler);
    print_mem("bitti");

done:
    printf("LLM_DONE\n");
    fflush(stdout);
    vTaskDelete(NULL);
}

void app_main(void) {
    // Ayri gorev: buyuk yigin (encode() sprintf, qsort vb.) ve cekirdek 0'a sabit. generate_ids'i
    // cagiran gorev cekirdek 0'da kalmali: cekirdek 1 iscisi (llm.c par_for) cekirdek 1'e sabit.
    xTaskCreatePinnedToCore(llm_task, "llm", 16 * 1024, NULL, 5, NULL, 0);
}
