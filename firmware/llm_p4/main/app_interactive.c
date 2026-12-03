/*
 * app_interactive.c - interaktif "asistan" modu (CONFIG_LLM_APP_MODE_INTERACTIVE).
 *
 * Akis:  konsol satiri  --\
 *                          +--> istek kuyrugu --> llm gorevi: prompt kur (bpe_encode, egitimdeki
 *        POST /cmd     --/                       sohbet sablonu) -> gramerli greedy uretim ->
 *                                                "JSON: ..." + "STATS: ..." -> WiFi varsa sunucuya
 *                                                HTTP POST -> "REPLY: ..."
 * WiFi: ESP32-P4'te radyo yok; karttaki ESP32-C6 SDIO uzerinden esp_hosted ile baglanir,
 * esp_wifi_remote standart esp_wifi API'sini saglar (bu dosya yalnizca esp_wifi_* cagirir).
 * Kopma olursa arka planda artan aralikla (2..30 s) yeniden baglanir; ag hatalari uretimi
 * etkilemez (yalnizca "SUNUCU:" satirinda yazilir).
 * Prompt kurucu, cikti metni ve istek govdesi assistant.c'de (PC'de test/host_assistant.c ile
 * HF tokenizer'a ve protokole karsi dogrulanir: test/check_interactive_pc.py).
 */
#include "sdkconfig.h"

#if CONFIG_LLM_APP_MODE_INTERACTIVE
#if !CONFIG_LLM_GRAMMAR
#error "Interaktif mod JSON gramerini gerektirir: menuconfig'te LLM_GRAMMAR'i acin"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cJSON.h"
#include "esp_event.h"
#include "esp_http_client.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "nvs_flash.h"
#if CONFIG_LLM_CMD_SERVER
#include "esp_http_server.h"
#endif
#if CONFIG_ESP_CONSOLE_UART
#include "driver/uart.h"
#include "driver/uart_vfs.h"
#endif
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#endif

#include "app_interactive.h"
#include "assistant.h"
#include "bpe_encode.h"
#include "constrained.h"

static const char *TAG = "asistan";

extern const uint8_t llm_grammar_start[] asm("_binary_llm_grammar_bin_start");
extern const uint8_t llm_grammar_end[] asm("_binary_llm_grammar_bin_end");
extern const uint8_t llm_bpe_start[] asm("_binary_llm_bpe_bin_start");
extern const uint8_t llm_bpe_end[] asm("_binary_llm_bpe_bin_end");

typedef struct {
    char text[ASST_MAX_TEXT + 1];
    int from_http;
    SemaphoreHandle_t done; // yalnizca from_http: islem bitince verilir
    char *resp;             // yalnizca from_http: yanit govdesi (cJSON_free)
} Req;

static QueueHandle_t s_q;
static SemaphoreHandle_t s_console_done;
static EventGroupHandle_t s_net;
#define NET_UP BIT0
static int s_wifi_on;

// ---------------------------------------------------------------- WiFi
static esp_timer_handle_t s_retry_timer;
static int s_retry_s = 2;

static int s_fail201;       // art arda 201 (NO_AP_FOUND) sayisi
static int s_scan_pending;  // tarama basladi, SCAN_DONE bekleniyor

static const char *auth_name(int a) {
    switch (a) {
    case WIFI_AUTH_OPEN: return "OPEN";
    case WIFI_AUTH_WEP: return "WEP";
    case WIFI_AUTH_WPA_PSK: return "WPA";
    case WIFI_AUTH_WPA2_PSK: return "WPA2";
    case WIFI_AUTH_WPA_WPA2_PSK: return "WPA/WPA2";
    case WIFI_AUTH_WPA3_PSK: return "WPA3";
    case WIFI_AUTH_WPA2_WPA3_PSK: return "WPA2/WPA3";
    default: return "diger";
    }
}

// Tarama sonucunu logla (SCAN_DONE olayinda): SSID, kanal, RSSI, authmode
static void log_scan(void) {
    uint16_t n = 0;
    esp_wifi_scan_get_ap_num(&n);
    uint16_t cap = n > 24 ? 24 : n;
    wifi_ap_record_t *r = cap ? calloc(cap, sizeof(*r)) : NULL;
    if (r && esp_wifi_scan_get_ap_records(&cap, r) == ESP_OK) {
        ESP_LOGW(TAG, "WiFi taramasi: %u AP goruldu (ilk %u listelenir; hedef '%s')", n, cap, CONFIG_LLM_WIFI_SSID);
        for (int i = 0; i < cap; i++)
            ESP_LOGW(TAG, "  AP %-24s kanal %2d rssi %4d auth %s%s", (char *)r[i].ssid, r[i].primary, r[i].rssi,
                     auth_name(r[i].authmode), strcmp((char *)r[i].ssid, CONFIG_LLM_WIFI_SSID) == 0 ? "  <== HEDEF" : "");
    } else {
        ESP_LOGW(TAG, "WiFi taramasi: %u AP, kayitlar okunamadi", n);
    }
    free(r);
}

static void retry_cb(void *arg) {
    (void)arg;
    if (s_scan_pending) { // SCAN_DONE gelmedi: zaman asimi, yine de baglan
        s_scan_pending = 0;
        ESP_LOGW(TAG, "WiFi taramasi zaman asimi");
        esp_wifi_connect();
        return;
    }
    // ilk 201'de ve sonra her 5 denemede bir tarama yap (baglanmadan once; bitince baglanilir)
    if (s_fail201 > 0 && (s_fail201 == 1 || s_fail201 % 5 == 0)) {
        wifi_scan_config_t sc = { .show_hidden = true, .scan_type = WIFI_SCAN_TYPE_ACTIVE };
        if (esp_wifi_scan_start(&sc, false) == ESP_OK) {
            s_scan_pending = 1;
            esp_timer_start_once(s_retry_timer, 15ULL * 1000000ULL);
            return;
        }
        ESP_LOGW(TAG, "WiFi taramasi baslatilamadi");
    }
    esp_wifi_connect();
}

static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data) {
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_net, NET_UP);
        const wifi_event_sta_disconnected_t *d = data;
        if (d && d->reason == WIFI_REASON_NO_AP_FOUND) s_fail201++;
        else s_fail201 = 0;
        ESP_LOGW(TAG, "WiFi baglanti yok (sebep %d), %d s sonra tekrar", d ? d->reason : -1, s_retry_s);
        esp_timer_stop(s_retry_timer);
        esp_timer_start_once(s_retry_timer, (uint64_t)s_retry_s * 1000000ULL);
        s_retry_s = s_retry_s * 2 > 30 ? 30 : s_retry_s * 2;
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_SCAN_DONE) {
        if (s_scan_pending) {
            s_scan_pending = 0;
            esp_timer_stop(s_retry_timer);
            log_scan();
            esp_wifi_connect();
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        const ip_event_got_ip_t *e = data;
        s_retry_s = 2;
        s_fail201 = 0;
        xEventGroupSetBits(s_net, NET_UP);
        printf("\nNET: WiFi bagli, IP " IPSTR " (sunucu %s%s)\n", IP2STR(&e->ip_info.ip), CONFIG_LLM_SERVER_URL,
#if CONFIG_LLM_CMD_SERVER
               "; cihaz ucu: POST http://<IP>/cmd"
#else
               ""
#endif
        );
        fflush(stdout);
    }
}

static void wifi_start(void) {
    esp_err_t e = nvs_flash_init();
    if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        e = nvs_flash_init();
    }
    if (e != ESP_OK) { ESP_LOGE(TAG, "nvs: %s", esp_err_to_name(e)); return; }
    if ((e = esp_netif_init()) != ESP_OK || ((e = esp_event_loop_create_default()) != ESP_OK && e != ESP_ERR_INVALID_STATE)) {
        ESP_LOGE(TAG, "netif/event: %s", esp_err_to_name(e));
        return;
    }
    esp_netif_create_default_wifi_sta();
    const esp_timer_create_args_t ta = { .callback = retry_cb, .name = "wifi_retry" };
    esp_timer_create(&ta, &s_retry_timer);
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    if ((e = esp_wifi_init(&cfg)) != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_init (esp_hosted / ESP32-C6): %s - yalnizca konsol", esp_err_to_name(e));
        return;
    }
    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, NULL);
    wifi_config_t wc = { 0 };
    strlcpy((char *)wc.sta.ssid, CONFIG_LLM_WIFI_SSID, sizeof(wc.sta.ssid));
    strlcpy((char *)wc.sta.password, CONFIG_LLM_WIFI_PASSWORD, sizeof(wc.sta.password));
    wc.sta.threshold.authmode = WIFI_AUTH_OPEN; // en dusuk esik: WPA/WPA2/karisik her sifrelemeyi kabul et
    wc.sta.pmf_cfg.capable = true;
    wc.sta.pmf_cfg.required = false;
    wc.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
    wc.sta.sort_method = WIFI_CONNECT_AP_BY_SIGNAL;
    esp_wifi_set_mode(WIFI_MODE_STA);
    if (CONFIG_LLM_WIFI_COUNTRY[0]) { // kanal 1-13 (varsayilan ulkede 12/13 kapali olabilir)
        esp_err_t ce = esp_wifi_set_country_code(CONFIG_LLM_WIFI_COUNTRY, true);
        ESP_LOGI(TAG, "ulke kodu %s: %s", CONFIG_LLM_WIFI_COUNTRY, esp_err_to_name(ce));
    }
    esp_wifi_set_config(WIFI_IF_STA, &wc);
    if ((e = esp_wifi_start()) != ESP_OK) { ESP_LOGE(TAG, "esp_wifi_start: %s", esp_err_to_name(e)); return; }
    s_wifi_on = 1;
    ESP_LOGI(TAG, "WiFi baslatildi, '%s' agina baglaniliyor (arka planda)", CONFIG_LLM_WIFI_SSID);
}

// Sunucuya POST; yanitin "reply" alani reply'a. Donus: HTTP durum kodu ya da <0 hata.
static int post_to_server(const char *body, char *reply, size_t cap) {
    reply[0] = '\0';
    esp_http_client_config_t cfg = {
        .url = CONFIG_LLM_SERVER_URL,
        .method = HTTP_METHOD_POST,
        .timeout_ms = CONFIG_LLM_HTTP_TIMEOUT_MS,
    };
    esp_http_client_handle_t c = esp_http_client_init(&cfg);
    if (!c) return -1;
    esp_http_client_set_header(c, "Content-Type", "application/json");
    int len = (int)strlen(body), status = -2;
    esp_err_t e = esp_http_client_open(c, len);
    if (e == ESP_OK && esp_http_client_write(c, body, len) == len) {
        esp_http_client_fetch_headers(c);
        status = esp_http_client_get_status_code(c);
        char *buf = malloc(2048);
        int n = 0;
        if (buf) {
            int r;
            while (n < 2047 && (r = esp_http_client_read(c, buf + n, 2047 - n)) > 0) n += r;
            buf[n] = '\0';
            if (asst_parse_reply(buf, reply, cap) != 0) snprintf(reply, cap, "%.*s", 200, buf);
            free(buf);
        }
    } else {
        ESP_LOGW(TAG, "HTTP: %s", esp_err_to_name(e));
        status = -3;
    }
    esp_http_client_close(c);
    esp_http_client_cleanup(c);
    return status;
}

// ---------------------------------------------------------------- HTTP POST /cmd
#if CONFIG_LLM_CMD_SERVER
static esp_err_t cmd_handler(httpd_req_t *req) {
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    Req *r = calloc(1, sizeof(Req));
    if (!r) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "bellek yok");
    int got = 0, total = req->content_len;
    while (got < total && got < ASST_MAX_TEXT) {
        int k = httpd_req_recv(req, r->text + got, ASST_MAX_TEXT - got);
        if (k == HTTPD_SOCK_ERR_TIMEOUT) continue;
        if (k <= 0) { free(r); return ESP_FAIL; }
        got += k;
    }
    r->text[got] = '\0';
    r->from_http = 1;
    r->done = xSemaphoreCreateBinary();
    if (!r->done || xQueueSend(s_q, &r, 0) != pdTRUE) {
        if (r->done) vSemaphoreDelete(r->done);
        free(r);
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "{\"error\":\"busy\"}");
    }
    xSemaphoreTake(r->done, portMAX_DELAY); // uretim sinirli (en fazla LLM_MAX_NEW token)
    httpd_resp_set_type(req, "application/json");
    esp_err_t e = httpd_resp_sendstr(req, r->resp ? r->resp : "{\"error\":\"empty\"}");
    cJSON_free(r->resp);
    vSemaphoreDelete(r->done);
    free(r);
    return e;
}

static void cmd_server_start(void) {
    httpd_config_t conf = HTTPD_DEFAULT_CONFIG();
    conf.stack_size = 6144;
    httpd_handle_t h = NULL;
    if (httpd_start(&h, &conf) != ESP_OK) { ESP_LOGE(TAG, "HTTP sunucu baslatilamadi"); return; }
    static const httpd_uri_t u = { .uri = "/cmd", .method = HTTP_POST, .handler = cmd_handler };
    httpd_register_uri_handler(h, &u);
    ESP_LOGI(TAG, "cihaz ucu hazir: POST /cmd (port %d)", conf.server_port);
}
#endif

// ---------------------------------------------------------------- konsol
static void console_task(void *arg) {
    (void)arg;
#if CONFIG_ESP_CONSOLE_UART
    uart_driver_install(CONFIG_ESP_CONSOLE_UART_NUM, 512, 0, 0, NULL, 0);
    uart_vfs_dev_use_driver(CONFIG_ESP_CONSOLE_UART_NUM);
    uart_vfs_dev_port_set_rx_line_endings(CONFIG_ESP_CONSOLE_UART_NUM, ESP_LINE_ENDINGS_CR);
    uart_vfs_dev_port_set_tx_line_endings(CONFIG_ESP_CONSOLE_UART_NUM, ESP_LINE_ENDINGS_CRLF);
#elif CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    usb_serial_jtag_driver_config_t uc = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb_serial_jtag_driver_install(&uc);
    usb_serial_jtag_vfs_use_driver();
    usb_serial_jtag_vfs_set_rx_line_endings(ESP_LINE_ENDINGS_CR);
    usb_serial_jtag_vfs_set_tx_line_endings(ESP_LINE_ENDINGS_CRLF);
#endif
    setvbuf(stdin, NULL, _IONBF, 0);
    static char line[ASST_MAX_TEXT + 1];
    for (;;) {
        printf("\n> ");
        fflush(stdout);
        int n = 0, c;
        while ((c = fgetc(stdin)) != EOF && c != '\n' && c != '\r') {
            if (c == 0x08 || c == 0x7F) {
                if (n > 0) { n--; fputs("\b \b", stdout); fflush(stdout); }
                continue;
            }
            // Port açılırken gelen çöp bayt (ör. 0xFF) satırın başına yapışmasın
            if (n == 0 && (c >= 0x80 || c < 0x20)) continue;
            if (n < ASST_MAX_TEXT) { line[n++] = (char)c; putchar(c); fflush(stdout); }
        }
        if (c == EOF) { clearerr(stdin); vTaskDelay(pdMS_TO_TICKS(20)); }
        line[n] = '\0';
        printf("\n");
        if (n == 0) continue;
        Req *r = calloc(1, sizeof(Req));
        if (!r) continue;
        memcpy(r->text, line, (size_t)n + 1);
        xQueueSend(s_q, &r, portMAX_DELAY);
        xSemaphoreTake(s_console_done, portMAX_DELAY);
    }
}

// ---------------------------------------------------------------- ana dongu
void app_interactive_net_start(void) {
    s_q = xQueueCreate(4, sizeof(Req *));
    s_console_done = xSemaphoreCreateBinary();
    s_net = xEventGroupCreate();
    if (CONFIG_LLM_WIFI_SSID[0]) {
        wifi_start();
#if CONFIG_LLM_CMD_SERVER
        if (s_wifi_on) cmd_server_start();
#endif
    } else {
        ESP_LOGI(TAG, "WiFi SSID bos: yalnizca konsol (menuconfig > LLM > Interaktif mod ayarlari)");
    }
}

static void handle(Req *r, Transformer *t, Tokenizer *tok, const CGrammar *g, const BpeEncoder *enc, int *prompt,
                   int *gen, char *out, size_t out_cap) {
    int max_new = CONFIG_LLM_MAX_NEW, eos = CONFIG_LLM_EOS_ID;
    int max_prompt = t->config.seq_len - max_new + 1;
    int trunc = 0;
    char *body = NULL;
    int n = asst_build_prompt(enc, r->text, prompt, max_prompt, &trunc);
    printf("%s %s\n", r->from_http ? "HTTP>" : "CMD:", r->text);
    if (n <= 0) {
        printf("HATA: bos ya da kodlanamayan cumle\n");
        goto finish;
    }
    if (trunc) printf("NOT: cumle %d token'lik prompt sinirina sigmadigi icin kisaltildi\n", max_prompt);
    GenIdsStats st;
    if (generate_ids(t, tok, g, prompt, n, max_new, 1, eos, gen, NULL, NULL, NULL, NULL, &st) != 0) {
        printf("HATA: uretim basarisiz\n");
        goto finish;
    }
    asst_output_text(tok, gen, st.n_gen, eos, out, out_cap);
    AsstStats as = { st.n_gen, (st.t_prefill_us + st.t_gen_us) / 1000.0, st.tok_per_s, st.cores };
    printf("JSON: %s\n", out);
    printf("STATS: n_tokens=%d ms=%.1f tok_s=%.2f cores=%d n_prompt=%d prefix_len=%d skipped=%d\n", as.n_tokens, as.ms,
           as.tok_s, as.cores, n, st.prefix_len, st.n_skipped);
    fflush(stdout);
    body = asst_request_body(r->text, out, &as);
    if (!body) { printf("HATA: istek govdesi (bellek)\n"); goto finish; }
    static char reply[512];
    reply[0] = '\0';
    int sent = 0;
    if (s_wifi_on && (xEventGroupGetBits(s_net) & NET_UP)) {
        int status = post_to_server(body, reply, sizeof(reply));
        if (status >= 200 && status < 300) { sent = 1; printf("REPLY: %s\n", reply); }
        else printf("SUNUCU: hata (%d) %s\n", status, reply);
    } else if (s_wifi_on) {
        printf("SUNUCU: WiFi bagli degil, gonderilmedi (arka planda baglaniliyor)\n");
    }
    fflush(stdout);
    if (r->from_http) {
        cJSON *j = cJSON_Parse(body);
        if (j) {
            cJSON_AddBoolToObject(j, "sent", sent);
            if (sent) cJSON_AddStringToObject(j, "reply", reply);
            else cJSON_AddNullToObject(j, "reply");
            r->resp = cJSON_PrintUnformatted(j);
            cJSON_Delete(j);
        }
    }
finish:
    cJSON_free(body);
    if (r->from_http) xSemaphoreGive(r->done); // Req'i HTTP gorevi birakir
    else { free(r); xSemaphoreGive(s_console_done); }
}

void app_interactive_run(Transformer *t, Tokenizer *tok) {
    // generate_ids yalnizca bu (cekirdek 0'a sabit llm) gorevden cagrilir; konsol ve HTTP gorevleri
    // yalnizca kuyruga yazar. Cekirdek 1 iscisiyle ayni cekirdekte donen bekleme kilitlenebilir.
    if (xTaskGetCoreID(NULL) != 0) {
        ESP_LOGE(TAG, "llm gorevi cekirdek 0'a sabit degil (%d): 2 cekirdek bolme guvenli degil", (int)xTaskGetCoreID(NULL));
        return;
    }
    static CGrammar g;
    static BpeEncoder enc;
    if (cg_load_buffer(&g, llm_grammar_start, (size_t)(llm_grammar_end - llm_grammar_start)) != 0 ||
        bpe_load(&enc, llm_bpe_start, (size_t)(llm_bpe_end - llm_bpe_start)) != 0) {
        ESP_LOGE(TAG, "gramer / BPE tablosu yuklenemedi");
        return;
    }
    if (enc.vocab_size != t->config.vocab_size) {
        ESP_LOGE(TAG, "BPE vocab %d != model vocab %d (%s)", enc.vocab_size, t->config.vocab_size, CONFIG_LLM_PART_BPE_NAME);
        return;
    }
    int *prompt = malloc(t->config.seq_len * sizeof(int));
    int *gen = malloc(CONFIG_LLM_MAX_NEW * sizeof(int));
    char *out = malloc(1024);
    if (!prompt || !gen || !out) { ESP_LOGE(TAG, "bellek yok"); return; }
#if CONFIG_LLM_PREFIX_CACHE
    {
        // sabit onek = iki farkli ornek komutun prompt'larinin ortak basi (sohbet sablonu, asst_prefix_ids)
        int *pb = malloc(t->config.seq_len * sizeof(int));
        int np = pb ? asst_prefix_ids(&enc, t->config.seq_len - CONFIG_LLM_MAX_NEW + 1, prompt, pb) : 0;
        int64_t t0 = llm_time_us();
        int rc = np > 0 ? llm_prefix_cache_build(t, prompt, np) : 0;
        printf("LLM_PREFIX: len=%d build_ms=%.1f rc=%d\n", rc == 0 ? np : 0, (llm_time_us() - t0) / 1000.0, rc);
        free(pb);
    }
#endif
    printf("\nLLM_INTERACTIVE: seq_len=%d max_prompt=%d max_new=%d grammar=%s bpe=%s merges=%d cores=%d wifi=%s\n",
           t->config.seq_len, t->config.seq_len - CONFIG_LLM_MAX_NEW + 1, CONFIG_LLM_MAX_NEW, CONFIG_LLM_GRAMMAR_NAME,
           CONFIG_LLM_PART_BPE_NAME, enc.n_merges, llm_get_cores(), s_wifi_on ? CONFIG_LLM_WIFI_SSID : "yok");
    printf("Bir komut yazip Enter'a basin (orn. Set an alarm for 7 am).\n");
    fflush(stdout);
    xTaskCreatePinnedToCore(console_task, "console", 4096, NULL, 4, NULL, 0);
    for (;;) {
        Req *r;
        if (xQueueReceive(s_q, &r, portMAX_DELAY) == pdTRUE) handle(r, t, tok, &g, &enc, prompt, gen, out, 1024);
    }
}
#endif
