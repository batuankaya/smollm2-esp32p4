"""results/pruning.csv: budama olcumlerini (pruning_bpb.csv + task_eval.csv + prune_meta.json) birlestirir."""
import csv, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: os.path.join(ROOT, p)
bpb = {r["tag"]: r for r in csv.DictReader(open(R("results/pruning_bpb.csv"), encoding="utf-8"))}
task = {}
for r in csv.DictReader(open(R("results/task_eval.csv"), encoding="utf-8")):
    task[r["tag"]] = r  # son satir kazanir
rows = []
for hat, name, tags in [("A", "smol135", [(0, "bi"), (6, "bi"), (10, "bi"), (15, "bi"), (6, "last"), (10, "last")]),
                        ("B", "base135", [(0, "bi"), (6, "bi"), (10, "bi"), (15, "bi")])]:
    for k, s in tags:
        rem = 30 - k
        d = R(f"checkpoints/pruned/{name}_L{rem}" + ("" if s == "bi" else f"_{s}"))
        meta = json.load(open(os.path.join(d, "prune_meta.json")))
        tag = ("pruned" if hat == "A" else "base_pruned") + f"_L{rem}_{s}"
        ttag = tag + "_v2test"
        t = task.get(ttag, {}) if hat == "A" else {}
        rows.append({"hat": hat, "k": k, "strategy": s, "dropped": " ".join(map(str, meta["dropped"])),
                     "bpb": bpb[tag]["bpb"], "exact_match": t.get("exact_match", ""),
                     "intent_acc": t.get("intent_acc", ""), "slot_f1": t.get("slot_f1", ""),
                     "params": meta["n_params"], "test_n": t.get("n", ""), "tag": tag})
with open(R("results/pruning.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
