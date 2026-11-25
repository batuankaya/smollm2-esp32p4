<#
  idf.ps1 - Bu proje icin ESP-IDF derleme/yukleme yardimcisi (Windows PowerShell).

  NEDEN: Proje yolu ASCII disi karakter (Ü, ö) ve bosluk iceriyor. ESP-IDF v5.5 araclari
  (kconfgen, ldgen, ccache) bu yolda bozuluyor ve idf.py, subst/junction yollarini
  gercek yola cevirdigi icin onlarla da calismiyor. Cozum: projeyi bir subst surucusune
  (varsayilan P:) eslemek ve CMake + Ninja'yi dogrudan o surucude calistirmak
  (ESP-IDF'in resmi olarak destekledigi, idf.py'siz kullanim).
  Kalici cozum: depoyu ASCII ve bosluksuz bir yola (orn. C:\dl_proje) tasimak; o zaman
  dogrudan `idf.py build flash monitor` kullanilabilir.

  Kullanim:
    .\idf.ps1 build                         # yapilandir + derle
    .\idf.ps1 flash   -Port COM5            # derle + yukle
    .\idf.ps1 monitor -Port COM5            # seri monitor (cikis: Ctrl+])
    .\idf.ps1 compare -Port COM5            # reset at, seri log'u yakala, expected ile karsilastir
    .\idf.ps1 compare -Port COM5 -Expected test\expected_ternary.txt -Timeout 3600   # ternary prompt seti
    .\idf.ps1 menuconfig
    .\idf.ps1 clean
  Ek: -Defaults "sdkconfig.defaults;sdkconfig.defaults.sdcard"  (temiz derlemede uygulanir)
#>
param(
    [ValidateSet("build", "flash", "monitor", "compare", "menuconfig", "clean", "size")]
    [string]$Action = "build",
    [string]$Port = "",
    [string]$Drive = "P:",
    [string]$Defaults = "",
    [string]$Expected = "test\expected_260k.txt",
    [int]$Timeout = 300,
    [string]$IdfPath = "C:\Users\user\esp\esp-idf-v5.5.6",
    [string]$ToolsPath = "C:\Users\user\.espressif"
)
# Not: "Stop" kullanilmaz; PS 5.1 native komutlarin stderr ciktisini hata sayar.
$ErrorActionPreference = "Continue"
$proj = $PSScriptRoot

# 1) ESP-IDF ortamini etkinlestir
$env:IDF_TOOLS_PATH = $ToolsPath
. "$IdfPath\export.ps1" *> $null

# 2) ASCII surucu esle
if (-not (Test-Path "$Drive\CMakeLists.txt")) {
    subst $Drive "$proj"
    if (-not $?) { throw "subst $Drive basarisiz; -Drive ile baska bir harf deneyin" }
}
$src = "$Drive/"
$bld = "$Drive/build"

function Invoke-Configure {
    if (-not (Test-Path "$bld\build.ninja")) {
        $cm = @("-G", "Ninja", "-S", $src, "-B", $bld, "-DIDF_TARGET=esp32p4", "-DCCACHE_ENABLE=0")
        if ($Defaults -ne "") {
            $list = ($Defaults.Split(";") | ForEach-Object { "$Drive/$_" }) -join ";"
            $cm += "-DSDKCONFIG_DEFAULTS=$list"
        }
        cmake @cm
        if ($LASTEXITCODE -ne 0) { throw "cmake basarisiz" }
    }
}
function Get-PortOrFail { if ($Port -eq "") { throw "-Port COMx gerekli" }; return $Port }

switch ($Action) {
    "build" { Invoke-Configure; ninja -C $bld; if ($LASTEXITCODE -ne 0) { throw "derleme basarisiz" } }
    "size" { Invoke-Configure; ninja -C $bld size }
    "menuconfig" { Invoke-Configure; ninja -C $bld menuconfig }
    "clean" { if (Test-Path "$bld") { Remove-Item -Recurse -Force "$bld" }; if (Test-Path "$Drive\sdkconfig") { Remove-Item "$Drive\sdkconfig" } }
    "flash" {
        Invoke-Configure
        $env:ESPPORT = Get-PortOrFail
        $env:ESPBAUD = "921600"
        ninja -C $bld flash
        if ($LASTEXITCODE -ne 0) { throw "flash basarisiz" }
    }
    "monitor" {
        python -m esp_idf_monitor --port (Get-PortOrFail) --baud 115200 --target esp32p4 --toolchain-prefix riscv32-esp-elf- "$bld/llm_p4.elf"
    }
    "compare" {
        $log = Join-Path $proj "test\out\serial_$(Get-Date -Format yyyyMMdd_HHmmss).log"
        New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
        python "$proj\test\capture_serial.py" --port (Get-PortOrFail) --out $log --timeout $Timeout
        if ($LASTEXITCODE -ne 0) { throw "seri yakalama basarisiz" }
        $exp = if ([System.IO.Path]::IsPathRooted($Expected)) { $Expected } else { Join-Path $proj $Expected }
        python "$proj\test\compare_tokens.py" $log $exp --csv (Join-Path $proj "..\..\results\esp_compare.csv")
        exit $LASTEXITCODE
    }
}
