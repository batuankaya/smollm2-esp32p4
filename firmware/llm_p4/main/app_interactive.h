/*
 * app_interactive.h - interaktif asistan modu (CONFIG_LLM_APP_MODE_INTERACTIVE).
 */
#ifndef APP_INTERACTIVE_H
#define APP_INTERACTIVE_H

#include "llm.h"

// WiFi (SSID bossa hicbir sey yapmaz) ve istek kuyrugu; model yuklenmeden ONCE cagrilir ki
// esp_hosted/LWIP dahili RAM'i alsin, model kopyasi da PSRAM'de ag icin yer biraksin.
void app_interactive_net_start(void);

// Sonsuz dongu: konsoldan / POST /cmd'den cumle al -> uret -> yaz -> sunucuya gonder.
void app_interactive_run(Transformer *t, Tokenizer *tok);

#endif
