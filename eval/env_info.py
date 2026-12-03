"""Ortam, donanım, yazılım sürümleri ve SmolLM2-360M base parametre sayısını toplar.

Çıktı: results/env_info.csv (anahtar,değer,kaynak)
Kullanım:
    python eval/env_info.py
"""
import argparse
import csv
import glob
import os
import platform
import re
import subprocess
import sys

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_IDF_DIR = r"C:\Users\user\esp\esp-idf-v5.5.6"


def get_cpu_name():
    """Windows kayıt defterinden veya platform modülünden CPU adını okur."""
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            val = val.strip()
            if val:
                return val, "winreg:ProcessorNameString"
        except OSError:
            pass
    proc = platform.processor() or platform.machine()
    return proc, "platform.processor()"


def get_gpu_info():
    """torch.cuda ve varsa nvidia-smi üzerinden GPU adı ve VRAM bilgisini alır."""
    rows = []
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = torch.cuda.get_device_name(0)
        vram_gib = props.total_memory / (1024 ** 3)
        vram_mib = props.total_memory / (1024 ** 2)
        rows.append(("gpu_name", gpu_name, "torch.cuda.get_device_name(0)"))
        rows.append((
            "gpu_vram",
            f"{vram_gib:.2f} GiB ({int(round(vram_mib))} MiB)",
            "torch.cuda.get_device_properties(0).total_memory",
        ))
    else:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            if out:
                first = out.splitlines()[0].split(",")
                rows.append(("gpu_name", first[0].strip(), "nvidia-smi"))
                if len(first) > 1:
                    mib = float(first[1].strip())
                    rows.append((
                        "gpu_vram",
                        f"{mib / 1024:.2f} GiB ({int(round(mib))} MiB)",
                        "nvidia-smi",
                    ))
        except (OSError, subprocess.SubprocessError):
            pass
    return rows


def get_esp_idf_version(idf_dir: str):
    """ESP-IDF sürümünü sırayla version.txt, git describe veya klasör adından okur."""
    ver_txt = os.path.join(idf_dir, "version.txt")
    if os.path.isfile(ver_txt):
        with open(ver_txt, encoding="utf-8", errors="replace") as f:
            txt = f.read().strip()
        if txt:
            return txt, f"version.txt ({ver_txt})"

    if os.path.isdir(idf_dir):
        try:
            desc = subprocess.check_output(
                ["git", "-C", idf_dir, "describe", "--tags", "--always"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            if desc:
                return desc, f"git describe ({idf_dir})"
        except (OSError, subprocess.SubprocessError):
            pass
        return os.path.basename(os.path.normpath(idf_dir)), f"klasör adı ({idf_dir})"
    return None, None


def get_board_boot_info(root: str):
    """En yeni seri/karşılaştırma logundan kart çip revizyonu, CPU frekansı ve PSRAM hızını çeker."""
    patterns = [
        os.path.join(root, "firmware", "llm_p4", "test", "out", "serial_*.log"),
        os.path.join(root, "results", "esp_compare*.log"),
    ]
    candidates = []
    for pat in patterns:
        candidates.extend(glob.glob(pat))
    candidates.sort(key=os.path.getmtime, reverse=True)

    re_rev = re.compile(r"chip revision:\s*([^\r\n]+)")
    re_freq = re.compile(r"cpu freq:\s*(\d+)\s*Hz")
    re_psram_spd = re.compile(r"esp_psram:\s*Speed:\s*([^\r\n]+)")
    re_psram_sz = re.compile(r"esp_psram:\s*Found\s+(\S+)\s+PSRAM device")

    for path in candidates:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        m_rev = re_rev.search(text)
        m_freq = re_freq.search(text)
        m_psram = re_psram_spd.search(text)
        if m_rev or m_freq or m_psram:
            src_name = os.path.basename(path)
            rows = []
            if m_rev:
                rows.append(("board_chip_revision", m_rev.group(1).strip(), src_name))
            if m_freq:
                hz = int(m_freq.group(1))
                rows.append(("board_cpu_freq", f"{hz // 1_000_000} MHz ({hz} Hz)", src_name))
            if m_psram:
                rows.append(("board_psram_speed", m_psram.group(1).strip(), src_name))
            m_sz = re_psram_sz.search(text)
            if m_sz:
                rows.append(("board_psram_size", m_sz.group(1).strip(), src_name))
            return rows
    return []


def find_colab_gpu_info(root: str):
    """results/v4_colab/ altındaki CSV/JSON dosyalarında GPU model adı (A100 vb.) arar."""
    colab_dir = os.path.join(root, "results", "v4_colab")
    if not os.path.isdir(colab_dir):
        return []
    re_gpu = re.compile(r"\b(A100|H100|V100|L4|T4|P100|NVIDIA\s+[A-Za-z0-9_-]+)\b")
    found = []
    for fname in sorted(os.listdir(colab_dir)):
        if not fname.endswith((".csv", ".json")):
            continue
        fpath = os.path.join(colab_dir, fname)
        with open(fpath, encoding="utf-8", errors="replace") as f:
            txt = f.read()
        m = re_gpu.search(txt)
        if m:
            found.append(("colab_gpu", m.group(0), f"results/v4_colab/{fname}"))
            break
    return found


def get_smol360_base_params():
    """HF önbelleğinden HuggingFaceTB/SmolLM2-360M (base) yükler ve parametre sayısını hesaplar."""
    model_id = "HuggingFaceTB/SmolLM2-360M"
    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float32
    )
    n_params = sum(p.numel() for p in model.parameters())
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    cfg_desc = (
        f"layers={cfg.num_hidden_layers}, hidden={cfg.hidden_size}, "
        f"intermediate={cfg.intermediate_size}, heads={cfg.num_attention_heads}, "
        f"kv_heads={cfg.num_key_value_heads}, head_dim={hd}, "
        f"vocab={cfg.vocab_size}, tie_word_embeddings={cfg.tie_word_embeddings}"
    )
    return [
        ("smol360_base_n_params", str(n_params), f"HF cache: {model_id} (sum(p.numel()))"),
        ("smol360_base_config", cfg_desc, f"HF cache: {model_id} config.json"),
    ]


def collect_env_info(idf_dir: str):
    rows = []
    rows.extend(get_gpu_info())
    rows.append(("cuda_version", str(torch.version.cuda), "torch.version.cuda"))
    rows.append(("torch_version", torch.__version__, "torch.__version__"))
    rows.append(("transformers_version", transformers.__version__, "transformers.__version__"))
    rows.append(("python_version", platform.python_version(), "platform.python_version()"))

    cpu_name, cpu_src = get_cpu_name()
    rows.append(("cpu_name", cpu_name, cpu_src))
    rows.append(("cpu_logical_cores", str(os.cpu_count()), "os.cpu_count()"))

    idf_ver, idf_src = get_esp_idf_version(idf_dir)
    if idf_ver:
        rows.append(("esp_idf_version", idf_ver, idf_src))

    rows.extend(get_board_boot_info(ROOT))
    rows.extend(find_colab_gpu_info(ROOT))
    rows.extend(get_smol360_base_params())
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--idf-dir", default=DEFAULT_IDF_DIR)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "env_info.csv"))
    args = ap.parse_args()

    rows = collect_env_info(args.idf_dir)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["anahtar", "değer", "kaynak"])
        w.writerows(rows)

    for k, v, s in rows:
        print(f"{k:24s} = {v}  [{s}]")
    print(f"\n{len(rows)} satır yazıldı -> {args.out}")


if __name__ == "__main__":
    main()
