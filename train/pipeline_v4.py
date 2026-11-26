"""Hat A (komut -> JSON) v4 hattının tamamı: tek komut, kaldığı yerden devam eder.

    python train/pipeline_v4.py              # başlat / devam (aynı komut)
    python train/pipeline_v4.py --status     # aşama + kuyruk durumu
    python train/pipeline_v4.py --only sft135,sft360   # yalnızca bazı aşamalar
    python train/pipeline_v4.py --group_qat  # (sonra) grup ölçekli QAT kuyruğunu da çalıştır

Yollar (ortam değişkenleri; Colab'da çıktılar Drive'da olsun ki kopma sonrası devam edilsin):
    V4_OUT    çıktı kökü. Varsayılan: /content/drive/MyDrive/smollm_esp/lineA_v4 (Drive bağlıysa),
              yoksa <repo>/checkpoints/lineA_v4
    V4_TRAIN  data/commands/v4/train.jsonl     V4_VAL   data/commands/v4/val.jsonl
    V4_DEV    data/commands/dev_v3.jsonl  (MODEL SEÇİMİ: early stopping / en iyi checkpoint EM'i)
    V4_TEST   data/commands/test_v3.jsonl (YALNIZCA son değerlendirme; hiçbir seçimde kullanılmaz)
    V4_DRAFT  data/commands/test_draft.jsonl (eski test, yalnızca son değerlendirme)

Aşamalar (her biri bitince <V4_OUT>/_stages/<ad>.done yazılır; varsa atlanır):
  sft135    SmolLM2-135M-Instruct SFT v4  -> sft/smol135_v4   (öğrenci kaynağı)
  sft360    SmolLM2-360M-Instruct SFT v4  -> sft/smol360_v4   (öğretmen)
            sft.py --val V4_VAL (val loss) --select_val V4_DEV (en iyi/early stopping EM'i)
  vocab8k / vocab16k   vocab_reduce.py smol135_v4 -> vocab8192|vocab16384/smol135_v4 (görev verisi v4)
  prune8k24 / prune16k24 / prune16k20   BI budama (komut kalibrasyonu v4) -> pruned/v*_smol135v4_L*
            (L30 = budamasız vocab modeli)
  distill   run_queue.py train/queues/v4_lineA_distill.json  (--val V4_DEV)
  qat       run_queue.py train/queues/v4_lineA_qat.json      (satır ölçekli ternary)
  qat_group (yalnızca --group_qat) train/queues/v4_lineA_qat_group.json
  eval      her model x {dev3, test3, draft} x {normal, constrained} -> results/task_eval_v4.csv,
            özet results/v4_summary.csv. Etiket: <model>_<normal|constrained>__<küme>; CSV'de olan atlanır.
Kuyruk şablonlarındaki ${V4_OUT} vb. yer tutucular doldurulup <V4_OUT>/_queues/ altına yazılır;
run_queue.py kendi devam mantığıyla (state/, DONE.json, EVAL_DONE.json) çalışır.
--dry_run: her aşama birkaç adımlık (CPU deneme; ör. 50 örneklik altkümeyle) — yalnızca bağlantı testi.
          Her şey ayrı bir köke (<V4_OUT>_dry) yazılır; gerçek koşu etkilenmez.
--force_lock: kilit eski (>24 sa) ve psutil ile doğrulanamıyorsa kilidi devral.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
DRIVE = "/content/drive/MyDrive"


def P(p):
    """Mutlak, ileri eğik çizgili yol (JSON/meta'da taşınabilir)."""
    p = p if os.path.isabs(p) else os.path.join(ROOT, p)
    return os.path.normpath(p).replace("\\", "/")


def paths(dry=False):
    out = os.environ.get("V4_OUT") or (f"{DRIVE}/smollm_esp/lineA_v4" if os.path.isdir(DRIVE)
                                       else os.path.join(ROOT, "checkpoints/lineA_v4"))
    if dry:
        out = out.rstrip("/\\") + "_dry"    # dry_run gerçek koşuyla işaret/CSV/kuyruk paylaşmaz
    d = {"V4_OUT": out,
         "V4_TRAIN": os.environ.get("V4_TRAIN", "data/commands/v4/train.jsonl"),
         "V4_VAL": os.environ.get("V4_VAL", "data/commands/v4/val.jsonl"),
         "V4_DEV": os.environ.get("V4_DEV", "data/commands/dev_v3.jsonl"),
         "V4_TEST": os.environ.get("V4_TEST", "data/commands/test_v3.jsonl"),
         "V4_DRAFT": os.environ.get("V4_DRAFT", "data/commands/test_draft.jsonl")}
    d = {k: P(v) for k, v in d.items()}
    for k in ("V4_TRAIN", "V4_VAL", "V4_DEV"):   # test dosyaları eğitime/seçime giremez
        assert "test" not in os.path.basename(d[k]), f"{k} bir test dosyası olamaz: {d[k]}"
    return d


class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def to_cli(d):
    out = []
    for k, v in d.items():
        if v is False or v is None:
            continue
        out.append(f"--{k}")
        if v is not True:
            out.append(str(v))
    return out


# ---------------------------------------------------------------- aşama tanımları
def stage_specs(D, dry):
    O = D["V4_OUT"]
    R = f"{O}/results"
    # SFT: v4 ~21.4k örnek (v2'nin ~3 katı) -> 2 epoch; dev EM ile early stopping
    sft_common = {"train": D["V4_TRAIN"], "val": D["V4_VAL"], "select_val": D["V4_DEV"],
                  "epochs": 2, "patience": 4, "val_max": 988, "val_em": 200, "log_every": 50}
    sft135 = {**sft_common, "model": "HuggingFaceTB/SmolLM2-135M-Instruct", "lr": 2e-4, "batch_size": 32,
              "eval_every": 150}                       # 669 adım/epoch
    sft360 = {**sft_common, "model": "HuggingFaceTB/SmolLM2-360M-Instruct", "lr": 1e-4, "batch_size": 16,
              "eval_every": 300}                       # 1338 adım/epoch
    vocab = {"task_data": D["V4_TRAIN"], "csv": f"{R}/vocab.csv"}
    prune = {"calib": "commands", "calib_data": D["V4_TRAIN"], "strategy": "bi",
             "out_root": f"{O}/pruned", "bi_csv": f"{R}/bi_scores.csv"}
    if dry:
        for a in (sft135, sft360):
            a.update(max_steps=2, eval_every=1, val_max=8, val_em=4, log_every=1, batch_size=4)
        vocab["general"] = "wikitext2_train:0"
        prune["n_calib"] = 16
    S = []
    for name, out, a in (("sft135", "smol135_v4", sft135), ("sft360", "smol360_v4", sft360)):
        S.append((name, f"{O}/sft/{out}",
                  [PY, "train/sft.py", "--out", f"{O}/sft/{out}", "--log", f"{O}/logs/sft_{out}.log"] + to_cli(a)))
    for V in (8192, 16384):
        out = f"{O}/vocab{V}/smol135_v4"
        S.append((f"vocab{V // 1024}k", out,
                  [PY, "train/vocab_reduce.py", "--src", f"{O}/sft/smol135_v4", "--vocab_size", str(V),
                   "--out", out] + to_cli(vocab)))
    for V, L in ((8192, 24), (16384, 24), (16384, 20)):
        name = f"v{V}_smol135v4"
        S.append((f"prune{V // 1024}k{L}", f"{O}/pruned/{name}_L{L}",
                  [PY, "train/prune.py", "--src", f"{O}/vocab{V}/smol135_v4", "--k", str(30 - L),
                   "--name", name] + to_cli(prune)))
    return S


QUEUES = [("distill", "v4_lineA_distill"), ("qat", "v4_lineA_qat"), ("qat_group", "v4_lineA_qat_group")]


def subst(x, D):
    if isinstance(x, str):
        for k, v in D.items():
            x = x.replace("${" + k + "}", v)
        assert "${" not in x, f"doldurulmamış yer tutucu: {x}"
        return x
    if isinstance(x, list):
        return [subst(v, D) for v in x]
    if isinstance(x, dict):
        return {k: (v if k.startswith("_") else subst(v, D)) for k, v in x.items()}
    return x


def materialize_queue(qname, D, dry):
    with open(os.path.join(ROOT, "train/queues", qname + ".json"), encoding="utf-8") as f:
        q = subst(json.load(f), D)
    if dry:
        q["defaults"]["args_A"].update(max_steps=2, eval_every=1, val_max=8, val_em=4, batch_size=4)
        q["defaults"]["args"].update(save_every=1, log_every=1)
        q["defaults"]["eval_args"].update(limit=5, dtype="fp32")
    qdir = os.path.join(D["V4_OUT"], "_queues")
    os.makedirs(qdir, exist_ok=True)
    path = os.path.join(qdir, qname + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(q, f, indent=1, ensure_ascii=False)
    return path, q


def eval_models(D):
    O = D["V4_OUT"]
    ms = [("smol135_v4", f"{O}/sft/smol135_v4", False, done_path(D, "sft135")),
          ("smol360_v4", f"{O}/sft/smol360_v4", False, done_path(D, "sft360"))]
    for _, qname in QUEUES:
        with open(os.path.join(ROOT, "train/queues", qname + ".json"), encoding="utf-8") as f:
            q = subst(json.load(f), D)
        for c in q["candidates"]:
            ms.append((c["name"], c["out"] + "/best", qname != "v4_lineA_distill",
                       c["out"] + "/EVAL_DONE.json"))
    return ms


# ---------------------------------------------------------------- çalıştırma
def run(cmd, log, child_log):
    log("$ " + " ".join(f'"{x}"' if " " in x else x for x in cmd))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    os.makedirs(os.path.dirname(child_log), exist_ok=True)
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


def done_path(D, name):
    return os.path.join(D["V4_OUT"], "_stages", name + ".done")


def mark_done(D, name, info):
    p = done_path(D, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **info}, f, indent=1, ensure_ascii=False)
    os.replace(p + ".tmp", p)


def csv_tags(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {r["tag"] for r in csv.DictReader(f)}


def run_eval(D, log, args):
    O = D["V4_OUT"]
    out_csv = f"{O}/results/task_eval_v4.csv"
    preds = f"{O}/results/preds"
    sets = [("dev3", D["V4_DEV"]), ("test3", D["V4_TEST"]), ("draft", D["V4_DRAFT"])]
    ok = True
    fp_path = f"{O}/results/eval_fingerprints.json"
    try:
        with open(fp_path, encoding="utf-8") as f:
            fps = json.load(f)
    except (OSError, ValueError):
        fps = {}
    for name, path, qat, marker in eval_models(D):
        if not os.path.exists(marker):
            log(f"[eval] {name}: bitiş işareti yok ({marker}) -> atlandı")
            continue
        if not os.path.isdir(path):
            log(f"[eval] {name}: {path} yok -> atlandı")
            continue
        fp = str(os.stat(marker).st_mtime_ns)
        stale = fps.get(name) != fp          # model sonradan değiştiyse eski etiketler geçersiz
        if stale and fps.get(name) is not None:
            log(f"[eval] {name}: model değişmiş -> yeniden değerlendirilecek")
        model_ok = True
        for sname, test in sets:
            for mode in ("normal", "constrained"):
                tag = f"{name}_{mode}__{sname}"
                if not stale and tag in csv_tags(out_csv):
                    continue
                if mode == "normal":
                    cmd = [PY, "eval/eval_commands.py", "--model", path, "--tag", tag, "--test", test,
                           "--out", out_csv, "--preds_dir", preds]
                    if qat or args.dry_run:
                        cmd += ["--dtype", "fp32"]
                else:
                    cmd = [PY, "eval/eval_constrained.py", "--model", path, "--tag", tag, "--test", test,
                           "--schema", "train/schema.py", "--out", out_csv, "--preds_dir", preds,
                           "--timing_out", f"{O}/results/constrained_timing_v4.csv",
                           "--device", args.cons_device]
                if args.dry_run:
                    cmd += ["--limit", "5"]
                rc = run(cmd, log, f"{O}/logs/eval.log")
                if rc:
                    log(f"[eval] HATA rc={rc}: {tag} (ayrıntı {O}/logs/eval.log)")
                    ok = False
                    model_ok = False
        if model_ok:
            fps[name] = fp
            os.makedirs(os.path.dirname(fp_path), exist_ok=True)
            with open(fp_path, "w", encoding="utf-8") as f:
                json.dump(fps, f, indent=1)
    write_summary(D, log)
    return ok


def write_summary(D, log):
    O = D["V4_OUT"]
    src = f"{O}/results/task_eval_v4.csv"
    if not os.path.exists(src):
        return
    rows = {}
    with open(src, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["tag"]] = r
    fields = ["model"] + [f"{m}_{k}__{s}" for s in ("dev3", "test3", "draft")
                          for m in ("normal", "constrained") for k in ("em", "schema_valid")] + ["n_dev3", "n_test3", "n_draft"]
    out = []
    for name, *_ in eval_models(D):
        row = {"model": name}
        for s in ("dev3", "test3", "draft"):
            for m in ("normal", "constrained"):
                r = rows.get(f"{name}_{m}__{s}")
                row[f"{m}_em__{s}"] = r["exact_match"] if r else ""
                row[f"{m}_schema_valid__{s}"] = r["schema_valid"] if r else ""
                if r:
                    row[f"n_{s}"] = r["n"]
        if any(v for k, v in row.items() if k != "model"):
            out.append(row)
    dst = f"{O}/results/v4_summary.csv"
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    log(f"özet -> {dst}")
    print(f"{'model':<20}{'dev3 EM n/k':>18}{'test3 EM n/k':>18}{'draft EM n/k':>18}")
    for r in out:
        g = lambda s: f"{r[f'normal_em__{s}'] or '-'}/{r[f'constrained_em__{s}'] or '-'}"
        print(f"{r['model']:<20}{g('dev3'):>18}{g('test3'):>18}{g('draft'):>18}")


def acquire_lock(path, log, force=False):
    if os.path.exists(path):
        try:
            pid = int(open(path).read().split()[0])
        except (ValueError, IndexError):
            pid = 0
        try:
            import psutil
            alive = pid and psutil.pid_exists(pid) and pid != os.getpid() and \
                "pipeline_v4" in " ".join(psutil.Process(pid).cmdline())
        except Exception as e:  # noqa: BLE001
            if not (force and time.time() - os.path.getmtime(path) > 24 * 3600):
                raise SystemExit(f"kilit ({path}) doğrulanamadı (psutil yok/hata: {e!r}); sessizce devralınmaz. "
                                 f"Çalışan pipeline yoksa kilidi silin ya da kilit >24 sa eskiyse --force_lock verin.")
            alive = False
        if alive:
            raise SystemExit(f"pipeline zaten çalışıyor (PID {pid}); kilit: {path}")
        log(f"eski kilit (PID {pid}) devralınıyor")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(str(os.getpid()))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", default="", help="virgülle aşama adları (sft135,...,distill,qat,eval)")
    ap.add_argument("--group_qat", action="store_true", help="grup ölçekli QAT kuyruğunu da çalıştır")
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--cons_device", default="cuda" if shutil.which("nvidia-smi") and
                    os.environ.get("CUDA_VISIBLE_DEVICES", "x") != "" else "cpu",
                    help="kısıtlı çözümleme cihazı (fp32); PC protokolü cpu idi")
    ap.add_argument("--force_lock", action="store_true", help="psutil doğrulaması yoksa >24 sa eski kilidi devral")
    ap.add_argument("--dry_run", action="store_true", help="birkaç adımlık bağlantı testi")
    args = ap.parse_args()

    D = paths(args.dry_run)
    O = D["V4_OUT"]
    specs = stage_specs(D, args.dry_run)
    names = [s[0] for s in specs] + ["distill", "qat"] + (["qat_group"] if args.group_qat else []) \
        + ([] if args.skip_eval else ["eval"])
    only = [x for x in args.only.split(",") if x]
    if only:
        bad = set(only) - set(names) - {"qat_group"}
        assert not bad, f"bilinmeyen aşama: {bad}"
        names = [n for n in names if n in only] + (["qat_group"] if "qat_group" in only and "qat_group" not in names else [])

    if args.status:
        print(f"V4_OUT = {O}")
        for k in ("V4_TRAIN", "V4_VAL", "V4_DEV", "V4_TEST", "V4_DRAFT"):
            print(f"  {k} = {D[k]}  ({'var' if os.path.exists(D[k]) else 'YOK'})")
        for n, outdir, _ in specs:
            print(f"  {n:12s} {'bitti' if os.path.exists(done_path(D, n)) else 'bekliyor':10s} {outdir}")
        for st, qn in QUEUES:
            qp, _ = materialize_queue(qn, D, args.dry_run)
            print(f"  [{st}] {qn}:", flush=True)
            subprocess.run([PY, "train/run_queue.py", qp, "--status"], cwd=ROOT)
        print(f"  eval: {len(csv_tags(O + '/results/task_eval_v4.csv'))} etiket -> {O}/results/task_eval_v4.csv")
        return 0

    for k in ("V4_TRAIN", "V4_VAL", "V4_DEV"):
        if not os.path.exists(D[k]):
            raise SystemExit(f"{k} yok: {D[k]}")
    log = Log(os.path.join(O, "logs", "pipeline.log"))
    lock = os.path.join(O, "pipeline.lock")
    acquire_lock(lock, log, args.force_lock)
    log(f"pipeline v4 hat A: V4_OUT={O} dry_run={args.dry_run} aşamalar={names}")
    failed = []
    try:
        for n, outdir, cmd in specs:
            if n not in names:
                continue
            if os.path.exists(done_path(D, n)):
                log(f"[{n}] bitti, atlanıyor")
                continue
            if n.startswith("sft") and os.path.isdir(outdir):
                shutil.rmtree(outdir)        # sft.py resume'suz; yarım koşu baştan
            t = time.time()
            rc = run(cmd, log, f"{O}/logs/{n}.stdout.log")
            if rc:
                log(f"[{n}] HATA rc={rc} (ayrıntı {O}/logs/{n}.stdout.log) -> pipeline durdu")
                return 1
            mark_done(D, n, {"cmd": cmd, "seconds": round(time.time() - t, 1), "out": outdir})
            log(f"[{n}] bitti ({time.time() - t:.0f} s) -> {outdir}")
        for st, qn in QUEUES:
            if st not in names:
                continue
            qp, _ = materialize_queue(qn, D, args.dry_run)
            try:
                os.remove(qp + ".lock")       # kuyruk kilidini yalnızca bu pipeline tutar
            except OSError:
                pass
            rc = run([PY, "train/run_queue.py", qp, "--log_dir", f"{O}/logs"], log, f"{O}/logs/{st}.stdout.log")
            log(f"[{st}] run_queue rc={rc}" + (" (başarısız aday var; tekrar çalıştırınca yeniden denenir)" if rc else ""))
            if rc:
                failed.append(st)
        if "eval" in names and not run_eval(D, log, args):
            failed.append("eval")
    except KeyboardInterrupt:
        log("Ctrl+C: durduruldu; devam için aynı komut")
        return 130
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass
    log(f"pipeline bitti; sorunlu: {failed or 'yok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
