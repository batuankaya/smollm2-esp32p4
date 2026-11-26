"""Distillation adaylarını sırayla eğiten, kaldığı yerden devam eden gece kuyruğu.

    python train/run_queue.py train/queues/example.json            # başlat / devam et (aynı komut)
    python train/run_queue.py train/queues/example.json --status   # yalnızca durum tablosu

Her aday için:
  1) <out>/EVAL_DONE.json varsa -> atla (tamamen bitmiş).
  2) <out>/DONE.json yoksa -> train/distill.py ... --resume çalıştır. --resume her
     zaman verilir: kayıtlı durum yoksa baştan başlar, varsa son sağlam durumdan
     sürer. Çökme (rc != 0, Ctrl+C değil) olursa --max_retries kez yeniden dener,
     yine olmazsa adayı FAILED diye loglar ve SIRADAKİNE geçer (gece durmasın);
     kuyruğun bir sonraki çalıştırılışında yeniden denenir.
  3) Değerlendirme (<out>/best üzerinde):
       hat A: eval/eval_commands.py  -> results/task_eval.csv (+ breakdown, preds)
       hat B: eval/bpb.py (WikiText-2 TEST) -> results/distill_bpb.csv
     sonra <out>/EVAL_DONE.json ve results/distill_queue.csv'ye bir özet satırı.
  4) delete_states=true ise <out>/state silinir (disk; ~1.4 GB/durum).
Ctrl+C ya da elektrik kesintisi: aynı komutu tekrar çalıştır. Aynı anda iki kuyruk
çalışmasın diye <kuyruk>.lock (PID) kullanılır.

Kuyruk dosyası (JSON):
{
  "defaults": {"teacher_A": "...", "teacher_B": "...", "args": {"alpha": 0.5, ...},
               "max_retries": 1, "delete_states": true},
  "candidates": [
    {"name": "A_v16k", "line": "A", "student": "checkpoints/vocab16384/...",
     "teacher": "(opsiyonel, yoksa teacher_A/B)", "out": "(opsiyonel) checkpoints/distill/<name>",
     "args": {"epochs": 10, "patience": 3}, "eval_args": {"limit": 0}}
  ]
}
"args" anahtarları distill.py argümanlarıdır (--anahtar değer; true -> bayrak).
Aday için isteğe bağlı "requires": bu dosya yoksa aday başlatılmaz (ör. önceki kuyruğun
<out>/EVAL_DONE.json'u: yarım kalmış bir best/'tan başlamayı önler).
defaults'ta isteğe bağlı: "summary_csv" (özet CSV'si), "tag_prefix" (eval etiketi öneki, varsayılan "distill_").
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
SUMMARY_CSV = os.path.join(ROOT, "results", "distill_queue.csv")
SUMMARY_FIELDS = ["timestamp", "queue", "name", "line", "student", "teacher", "out", "steps", "reason",
                  "tokens_seen", "train_time_s", "best_val", "eval_metric", "eval_value", "eval_csv"]


class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())


def absp(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def to_cli(d):
    out = []
    for k, v in d.items():
        if v is False or v is None:
            continue
        out.append(f"--{k}")
        if v is not True:
            out.append(str(v))
    return out


def load_queue(path):
    with open(path, encoding="utf-8") as f:
        q = json.load(f)
    dflt = q.get("defaults", {})
    cands = []
    for c in q["candidates"]:
        c = dict(c)
        c.setdefault("out", f"checkpoints/distill/{c['name']}")
        c.setdefault("teacher", dflt.get(f"teacher_{c['line']}"))
        c["args"] = {**dflt.get("args", {}), **dflt.get(f"args_{c['line']}", {}), **c.get("args", {})}
        c["eval_args"] = {**dflt.get("eval_args", {}), **c.get("eval_args", {})}
        c.setdefault("max_retries", dflt.get("max_retries", 1))
        c.setdefault("delete_states", dflt.get("delete_states", True))
        for k in ("summary_csv", "tag_prefix"):
            if k in dflt:
                c.setdefault(k, dflt[k])
        cands.append(c)
    names = [c["name"] for c in cands]
    assert len(names) == len(set(names)), "aday adları benzersiz olmalı"
    return cands


def missing_input(c):
    """Öğrenci klasörü ya da "requires" dosyası (ör. önceki kuyruğun EVAL_DONE.json'u) yoksa açıklama."""
    if not os.path.isdir(absp(c["student"])):
        return f"öğrenci YOK: {c['student']}"
    if c.get("requires") and not os.path.exists(absp(c["requires"])):
        return f"bekleniyor: {c['requires']}"
    return ""


def status(c):
    out = absp(c["out"])
    if os.path.exists(os.path.join(out, "EVAL_DONE.json")):
        return "done"
    if os.path.exists(os.path.join(out, "DONE.json")):
        return "trained (eval bekliyor)"
    st = os.path.join(out, "state")
    if os.path.isdir(st) and any(p.startswith("step_") and p.endswith(".pt") for p in os.listdir(st)):
        last = sorted(p for p in os.listdir(st) if p.startswith("step_") and p.endswith(".pt"))[-1]
        return f"yarım ({last})"
    return "bekliyor"


def run_child(cmd, log, child_log):
    """Alt süreci çalıştırır. Ctrl+C: Windows'ta konsoldaki tüm süreçlere gider; çocuğun
    ölmesini bekleyip KeyboardInterrupt'ı yukarı iletir."""
    log("$ " + " ".join(f'"{x}"' if " " in x else x for x in cmd))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(child_log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            return p.wait()
        except KeyboardInterrupt:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
            raise


def last_csv_row(path, tag):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("tag") == tag]
    return rows[-1] if rows else None


def train_candidate(c, log, qname):
    out = absp(c["out"])
    cmd = [PY, os.path.join(ROOT, "train/distill.py"), "--line", c["line"], "--student", c["student"],
           "--teacher", c["teacher"], "--out", out, "--resume"] + to_cli(c["args"])
    for attempt in range(c["max_retries"] + 1):
        t = time.time()
        log(f"[{c['name']}] eğitim başlıyor/devam ({status(c)}), deneme {attempt + 1}")
        rc = run_child(cmd, log, os.path.join(out, "stdout.log"))
        if rc == 0 and os.path.exists(os.path.join(out, "DONE.json")):
            log(f"[{c['name']}] eğitim bitti ({(time.time() - t) / 3600:.2f} saat bu oturumda)")
            return True
        log(f"[{c['name']}] distill.py rc={rc} -> {'yeniden denenecek' if attempt < c['max_retries'] else 'FAILED'}"
            f" (ayrıntı: {os.path.join(out, 'stdout.log')})")
        time.sleep(10)
    return False


def eval_candidate(c, log, qname):
    out = absp(c["out"])
    best = os.path.join(out, "best")
    tag = c.get("tag_prefix", "distill_") + c["name"]
    ea = dict(c["eval_args"])
    if c["line"] == "A":
        csv_path = absp(ea.pop("out", "results/task_eval.csv"))
        cmd = [PY, os.path.join(ROOT, "eval/eval_commands.py"), "--model", best, "--tag", tag,
               "--out", csv_path] + to_cli(ea)
        metric = "exact_match"
    else:
        csv_path = absp(ea.pop("out", "results/distill_bpb.csv"))
        cmd = [PY, os.path.join(ROOT, "eval/bpb.py"), "--model", best, "--tag", tag,
               "--out", csv_path] + to_cli(ea)
        metric = "bpb"
    rc = run_child(cmd, log, os.path.join(out, "eval_stdout.log"))
    if rc != 0:
        log(f"[{c['name']}] değerlendirme rc={rc} (ayrıntı: {os.path.join(out, 'eval_stdout.log')})")
        return False
    row = last_csv_row(csv_path, tag) or {}
    with open(os.path.join(out, "DONE.json"), encoding="utf-8") as f:
        done = json.load(f)
    summary = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "queue": qname, "name": c["name"],
               "line": c["line"], "student": c["student"], "teacher": c["teacher"], "out": c["out"],
               "steps": done["step"], "reason": done["reason"], "tokens_seen": done["tokens_seen"],
               "train_time_s": done["train_time_s"], "best_val": json.dumps(done["best"]),
               "eval_metric": metric, "eval_value": row.get(metric, ""),
               "eval_csv": os.path.relpath(csv_path, ROOT).replace("\\", "/")}
    summary_csv = absp(c.get("summary_csv", SUMMARY_CSV))
    new = not os.path.exists(summary_csv)
    with open(summary_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(summary)
        f.flush()
        os.fsync(f.fileno())
    tmp = os.path.join(out, "EVAL_DONE.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(out, "EVAL_DONE.json"))
    log(f"[{c['name']}] değerlendirme: {metric} = {summary['eval_value']} -> {summary['eval_csv']}")
    if c["delete_states"]:
        shutil.rmtree(os.path.join(out, "state"), ignore_errors=True)
        log(f"[{c['name']}] state/ silindi (best/ duruyor)")
    return True


def acquire_lock(path, log, force=False):
    if os.path.exists(path):
        try:
            pid = int(open(path).read().strip() or 0)
        except ValueError:
            pid = 0
        try:
            import psutil
            alive = pid and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower()
        except Exception as e:  # noqa: BLE001
            if not (force and time.time() - os.path.getmtime(path) > 24 * 3600):
                raise SystemExit(f"kilit ({path}) doğrulanamadı (psutil yok/hata: {e!r}); sessizce devralınmaz. "
                                 f"Çalışan kuyruk yoksa kilidi silin ya da kilit >24 sa eskiyse --force_lock verin.")
            alive = False
        if alive and pid != os.getpid():
            raise SystemExit(f"kuyruk zaten çalışıyor (PID {pid}); kilit: {path}")
        log(f"eski kilit bulundu (PID {pid}, çalışmıyor) -> devralınıyor")
    with open(path, "w") as f:
        f.write(str(os.getpid()))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("queue", help="train/queues/<ad>.json")
    ap.add_argument("--status", action="store_true", help="yalnızca durumu yazdır")
    ap.add_argument("--force_lock", action="store_true", help="psutil doğrulaması yoksa >24 sa eski kilidi devral")
    ap.add_argument("--only", default="", help="virgülle aday adları")
    ap.add_argument("--log_dir", default=os.path.join(ROOT, "logs"), help="queue_<ad>.log klasörü")
    args = ap.parse_args()
    qpath = absp(args.queue)
    qname = os.path.splitext(os.path.basename(qpath))[0]
    cands = load_queue(qpath)
    if args.only:
        keep = set(args.only.split(","))
        cands = [c for c in cands if c["name"] in keep]
    if args.status:
        for c in cands:
            miss = missing_input(c) if status(c) == "bekliyor" else ""
            print(f"  {c['name']:28s} {c['line']}  {status(c):28s} {c['out']}" + (f"  ({miss})" if miss else ""))
        return 0
    log = Log(os.path.join(args.log_dir, f"queue_{qname}.log"))
    lock = qpath + ".lock"
    acquire_lock(lock, log, args.force_lock)
    if os.name != "nt":
        signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    log(f"kuyruk {qname}: {len(cands)} aday: " + ", ".join(f"{c['name']}[{status(c)}]" for c in cands))
    failed = []
    try:
        for c in cands:
            st = status(c)
            if st == "done":
                log(f"[{c['name']}] zaten bitti, atlanıyor")
                continue
            if st == "bekliyor" and missing_input(c):
                log(f"[{c['name']}] {missing_input(c)} -> atlanıyor")
                failed.append(c["name"])
                continue
            os.makedirs(absp(c["out"]), exist_ok=True)
            if st != "trained (eval bekliyor)" and not train_candidate(c, log, qname):
                failed.append(c["name"])
                continue
            if not eval_candidate(c, log, qname):
                failed.append(c["name"])
    except KeyboardInterrupt:
        log("Ctrl+C: kuyruk durduruldu. Devam için aynı komutu tekrar çalıştır.")
        return 130
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass
    log(f"kuyruk bitti; başarısız: {failed or 'yok'}")
    for c in cands:
        log(f"  {c['name']:28s} {status(c)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
