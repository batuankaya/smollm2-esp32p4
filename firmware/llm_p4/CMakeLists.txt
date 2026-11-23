# ESP32-P4 uzerinde llama2.c tabanli LLM cikarimi
cmake_minimum_required(VERSION 3.16)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
# Sadece main'in ihtiyac duydugu bilesenleri derle (daha kisa derleme suresi)
idf_build_set_property(MINIMAL_BUILD ON)

project(llm_p4)
