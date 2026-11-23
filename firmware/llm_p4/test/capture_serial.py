#!/usr/bin/env python3
"""ESP32-P4'u resetleyip seri ciktiyi LLM_DONE gorulene (ya da zaman asimina) kadar
bir dosyaya kaydeder. Sonra: python compare_tokens.py <log>

Kullanim: python capture_serial.py --port COM5 --out serial.log [--timeout 300]
Gereksinim: pyserial (ESP-IDF Python ortaminda zaten var).
"""
import argparse
import sys
import time

import serial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=300.0, help="saniye")
    ap.add_argument("--no-reset", action="store_true", help="DTR/RTS ile reset atma")
    args = ap.parse_args()

    with serial.Serial(args.port, args.baud, timeout=0.5) as ser, open(args.out, "wb") as f:
        if not args.no_reset:
            # Klasik ESP otomatik reset devresi: RTS -> EN, DTR -> BOOT. BOOT=1 (normal acilis), EN darbesi.
            ser.dtr = False
            ser.rts = True
            time.sleep(0.1)
            ser.rts = False
        ser.reset_input_buffer()
        t0 = time.time()
        buf = b""
        while time.time() - t0 < args.timeout:
            chunk = ser.read(4096)
            if chunk:
                f.write(chunk)
                f.flush()
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
                buf = (buf + chunk)[-64:]
                if b"LLM_DONE" in buf:
                    print(f"\n[capture] LLM_DONE alindi, log: {args.out}")
                    return 0
        print(f"\n[capture] ZAMAN ASIMI ({args.timeout}s), log: {args.out}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
