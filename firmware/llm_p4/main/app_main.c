/*
 * app_main.c - ESP32-P4 uzerinde llama2.c tabanli cikarim (fp32).
 *
 * Akis: model+tokenizer yukle (flash'a gomulu ya da microSD) -> agirliklari PSRAM'e
 * yerlestir -> prompt ile uret -> metni, token ID listesini ve tok/s'yi seri porta yaz.
 *
 * Seri cikti bicimi (test/compare_tokens.py bunu okur):
 *   LLM_TOKENS: 1 403 407 ...        <- BOS dahil tum token dizisi
 *   LLM_STATS: tok_per_s=... ...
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

static int load_model(Transformer *t, Tokenizer *tok) {
    int64_t t0 = esp_timer_get_time();
    int rc;
#if CONFIG_LLM_MODEL_SOURCE_EMBEDDED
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
    if (rc != 0) { ESP_LOGE(TAG, "tokenizer yuklenemedi (%d)", rc); free_transformer(t); return rc; }
    int64_t t1 = esp_timer_get_time();
    const Config *c = &t->config;
    ESP_LOGI(TAG, "model: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d",
             c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads, c->vocab_size, c->seq_len);
    ESP_LOGI(TAG, "yukleme suresi: %.1f ms; agirliklar %s", (t1 - t0) / 1000.0,
             esp_ptr_external_ram(t->weights.wq) ? "PSRAM'de" : "PSRAM DISINDA (flash/dahili)");
    ESP_LOGI(TAG, "KV cache %s", esp_ptr_external_ram(t->state.key_cache) ? "PSRAM'de" : "dahili RAM'de");
    return 0;
}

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
    if (load_model(&transformer, &tokenizer) != 0) goto done;
    print_mem("model yuklendi");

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
    // Ayri gorev: buyuk yigin (encode() sprintf, qsort vb.) ve cekirdek 0'a sabit.
    xTaskCreatePinnedToCore(llm_task, "llm", 16 * 1024, NULL, 5, NULL, 0);
}
