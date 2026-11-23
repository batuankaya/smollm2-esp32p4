set(embed_files "")

# Gomulu mod: models/ altindaki secili dosyalari sabit adlarla (llm_model.bin, llm_tok.bin)
# derleme klasorune kopyala ve uygulama imajina gom. Boylece app_main.c'deki sembol adlari
# (_binary_llm_model_bin_start ...) hangi model secilirse secilsin degismez.
if(CONFIG_LLM_MODEL_SOURCE_EMBEDDED AND NOT CMAKE_BUILD_EARLY_EXPANSION)
    set(models_dir "${CMAKE_CURRENT_LIST_DIR}/../models")
    set(model_src "${models_dir}/${CONFIG_LLM_EMBED_MODEL_NAME}")
    set(tok_src "${models_dir}/${CONFIG_LLM_EMBED_TOKENIZER_NAME}")

    # stories260K / tok512 yoksa karpathy/tinyllamas (HF) deposundan indir, SHA256 dogrula.
    # (*.bin dosyalari .gitignore kapsaminda; git'e girmez.)
    set(hf "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K")
    set(sha_stories260K.bin "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696")
    set(sha_tok512.bin "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312")
    foreach(f ${CONFIG_LLM_EMBED_MODEL_NAME} ${CONFIG_LLM_EMBED_TOKENIZER_NAME})
        if(NOT EXISTS "${models_dir}/${f}")
            if(DEFINED sha_${f})
                message(STATUS "llm_p4: ${f} indiriliyor (${hf}/${f})")
                file(DOWNLOAD "${hf}/${f}" "${models_dir}/${f}"
                     EXPECTED_HASH SHA256=${sha_${f}} STATUS dl_status)
            else()
                message(FATAL_ERROR "llm_p4: models/${f} bulunamadi. Dosyayi firmware/llm_p4/models/ altina koyun.")
            endif()
        endif()
    endforeach()

    configure_file("${model_src}" "${CMAKE_CURRENT_BINARY_DIR}/llm_model.bin" COPYONLY)
    configure_file("${tok_src}" "${CMAKE_CURRENT_BINARY_DIR}/llm_tok.bin" COPYONLY)
    list(APPEND embed_files "${CMAKE_CURRENT_BINARY_DIR}/llm_model.bin" "${CMAKE_CURRENT_BINARY_DIR}/llm_tok.bin")
endif()

idf_component_register(SRCS "app_main.c" "llm.c"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES esp_timer esp_psram esp_hw_support heap fatfs sdmmc esp_driver_sdmmc
                       EMBED_FILES ${embed_files})

# Cikarim cekirdegi: her zaman -O2 (proje genelindeki optimizasyon ayarindan bagimsiz).
# -ffp-contract=off: a*b+c'nin tek FMA komutuna birlestirilmesini kapatir; x86 PC referansi
# ile bit-bit ayni float sonuclar icin (LLM_STRICT_FP). -ffast-math KULLANILMAZ.
set(llm_flags "-O2")
if(CONFIG_LLM_STRICT_FP)
    list(APPEND llm_flags "-ffp-contract=off")
endif()
set_source_files_properties(llm.c PROPERTIES COMPILE_OPTIONS "${llm_flags}")
