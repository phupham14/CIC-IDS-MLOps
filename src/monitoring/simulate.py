"""Mô phỏng vòng tái huấn luyện của Kịch bản 1 (tấn công mới): giám sát -> kích hoạt -> retrain -> so sánh -> promote.

Phát lại các lô của một kịch bản (mặc định s1_new_attacks) như drift.py, nhưng khi điều kiện retrain kích hoạt:
  1. Dữ liệu (cửa sổ mở rộng): train.parquet (lấy mẫu Benign như khi huấn luyện) + MỌI lô đã có nhãn đến lúc đó.
     Trong phần luồng đã có nhãn, 10% cuối theo thời gian của mỗi nhóm (ngày, nhãn) được thêm vào val, để
     early stopping và chọn ngưỡng có thấy tấn công mới. Lô chưa có nhãn và holdout không bao giờ được dùng.
  2. Huấn luyện XGBoost với tham số của champion hiện hành (không tune lại), ngưỡng chọn như models.yaml.
  3. compare.run_comparison: challenger vs champion trên test.parquet + phần holdout của các ngày đã qua
     (không chấm trên ngày tương lai), lớp mục tiêu = các lớp tấn công không có trong train.
  4. Đạt -> promote (@champion, cũ thành @previous); các lô sau dùng mô hình mới, dựng lại detector drift.
     Không đạt -> giữ champion.
  5. Sau mỗi lần quyết định, số liệu cộng dồn được đặt lại: lần kích hoạt sau cần bằng chứng mới (>= min_support
     mẫu của lớp đó kể từ quyết định), và cách lần trước ít nhất retrain_sim.min_batches_between lô.

Mô phỏng dùng registry riêng (retrain_sim.registry_name, mặc định cic-ids-binary-sim), khởi đầu bằng bản sao của
champion thật, nên không đụng tới @champion mà API đang dùng. Thời gian retrain coi như bằng 0 (mô hình mới dùng
ngay từ lô kế tiếp).

Chạy: python -m src.monitoring.simulate                           # s1_new_attacks, champion hiện tại
      python -m src.monitoring.simulate --skip-drift --push-url http://localhost:9091
Kết quả: reports/monitoring/retrain_<kịch bản>_v<bản đầu>.json, .csv, .png; MLflow experiment cic-ids-retrain-sim.
"""
import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from mlflow import MlflowClient

from src.models import compare as C
from src.models import data as D
from src.models import estimators as E
from src.models import metrics as M
from src.models import registry as R
from src.models import train as T
from src.models.train import log
from src.monitoring import drift as DR
from src.monitoring import scenarios as S


# ---------------------------------------------------------------------------------------------- dữ liệu retrain
def concat(splits):
    splits = [s for s in splits if s is not None and len(s)]
    return D.Split(pd.concat([s.X for s in splits], ignore_index=True), np.concatenate([s.y for s in splits]),
                   np.concatenate([s.label for s in splits]), np.concatenate([s.day for s in splits]))


def split_stream(batches, val_frac):
    """Gộp các lô đã có nhãn; 10% cuối theo thời gian của mỗi nhóm (ngày, nhãn) làm val. Trả về (train, val)."""
    data = concat([b.data for b in batches])
    times = np.concatenate([b.time if b.time is not None else np.full(len(b), np.datetime64("NaT"))
                            for b in batches])
    meta = pd.DataFrame({"day": data.day, "label": data.label, "time": times})
    meta = meta.sort_values(["day", "time"], kind="stable")                    # các lô vốn đã theo thời gian
    g = meta.groupby(["day", "label"], sort=False)
    pos, size = g.cumcount(), g["label"].transform("size")
    is_val = np.zeros(len(meta), dtype=bool)
    is_val[meta.index.to_numpy()] = (pos >= size - np.round(size * val_frac).astype(int)).to_numpy()
    return data.subset(np.flatnonzero(~is_val)), data.subset(np.flatnonzero(is_val))


def new_attack_labels(labels, known):
    return sorted({str(x) for x in labels} - set(known) - {M.BENIGN})


def holdout_upto(path, day, out_dir):
    """Phần holdout của các ngày <= day (ghi ra file để compare.py đọc)."""
    out = Path(out_dir) / f"holdout_upto_{day}.parquet"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        t = pq.read_table(path)
        pq.write_table(t.filter(pc.less_equal(t["meta_day"], day)), out)
    return out


# ---------------------------------------------------------------------------------------------- registry riêng
def sim_cfg(cfg, sim):
    """Bản sao cấu hình trỏ tới registry/experiment của mô phỏng."""
    c = copy.deepcopy(cfg)
    m = c["models"]
    assert sim["registry_name"] != m["registry"]["model_name"], "Mô phỏng phải dùng registry riêng"
    m["registry"]["model_name"] = sim["registry_name"]
    m["mlflow"]["experiment"] = sim["experiment"]
    m["mlflow"]["compare_experiment"] = sim["experiment"]
    return c


def seed_registry(cfg, sim_c, ref):
    """Tạo lại registry mô phỏng, phiên bản đầu = bản sao của `ref` (vd champion) trong registry thật."""
    real, name = cfg["models"]["registry"]["model_name"], sim_c["models"]["registry"]["model_name"]
    R.setup(sim_c["models"])
    src = R.get_version(real, ref)
    assert src is not None, f"Không tìm thấy '{ref}' của {real}"
    client = MlflowClient()
    try:
        client.delete_registered_model(name)
        log(f"Đã xóa registry mô phỏng cũ {name}")
    except mlflow.exceptions.MlflowException:
        pass
    mv = mlflow.register_model(R.model_uri(real, src.version), name,
                               tags={**(src.tags or {}), "copied_from": f"{real}/v{src.version}"})
    client.set_registered_model_alias(name, sim_c["models"]["registry"]["champion_alias"], str(mv.version))
    log(f"Registry mô phỏng {name}: v{mv.version} = bản sao {real} v{src.version} (@{ref})")
    return src, mv


def champion_params(cfg, mv, model_type):
    """Tham số huấn luyện của champion (từ run train_run_id nếu có), chỉ giữ các khóa của models.yaml."""
    base = dict(cfg["models"]["models"][model_type]["params"])
    keys = set(base) | set(cfg["models"]["models"][model_type].get("search") or {})
    run_id = (mv.tags or {}).get("train_run_id")
    if run_id:
        try:
            params = mlflow.get_run(run_id).data.params
            base.update({k: yaml.safe_load(v) for k, v in params.items() if k in keys})
        except mlflow.exceptions.MlflowException:
            pass
    return base


class Retrainer:
    """Huấn luyện challenger trên cửa sổ mở rộng và đăng ký (train), so sánh với champion (compare).

    Dùng chung cho mô phỏng (__call__ = train + compare có promote) và DAG Airflow (từng bước một task).
    max_train_rows: lấy mẫu phân tầng phần train gốc (demo nhẹ trong Docker); None = như models.yaml."""

    def __init__(self, cfg, sim_c, features, out_dir, params, model_type="xgb", stream_val_frac=0.1,
                 max_train_rows=None, run_prefix="retrain"):
        self.cfg, self.sim_c, self.features, self.out = cfg, sim_c, features, Path(out_dir)
        self.params, self.model_type = params, model_type
        self.stream_val_frac, self.max_train_rows, self.run_prefix = stream_val_frac, max_train_rows, run_prefix
        self._train = self._val = None
        self.known = None

    def base(self):
        if self._train is None:                                    # nạp một lần, dùng cho mọi lần retrain
            m, proc = self.cfg["models"]["data"], S.processed_dir(self.cfg)
            rows = self.max_train_rows or self.cfg["models"]["models"][self.model_type].get("max_train_rows")
            self._train = D.load_split(proc / "train.parquet", self.features, m["benign_frac_by_day"], m["seed"], rows)
            self._val = D.load_split(proc / "val.parquet", self.features)
            self.known = set(map(str, np.unique(self._train.label)))
            log(f"Dữ liệu gốc: train {len(self._train):,} dòng, val {len(self._val):,} dòng")
        return self._train, self._val

    def train(self, labeled, day, step):
        """Huấn luyện + đăng ký @challenger. labeled: các Batch đã có nhãn (theo thời gian)."""
        base_tr, base_va = self.base()
        add_tr, add_va = split_stream(labeled, self.stream_val_frac)
        tr, va = concat([base_tr, add_tr]), concat([base_va, add_va])
        targets = new_attack_labels(np.concatenate([b.data.label for b in labeled]), self.known)
        mc, name = self.sim_c["models"], self.sim_c["models"]["registry"]["model_name"]
        R.setup(mc)
        t0 = time.time()
        with mlflow.start_run(run_name=f"{self.run_prefix}-step{step:03d}-{day}") as run:
            spw = T.pos_weight(tr.y)
            mlflow.set_tags({"stage": "retrain", "model_type": self.model_type, "step": step, "day": day})
            mlflow.log_params({**self.params, "train_rows": len(tr), "val_rows": len(va),
                               "stream_train_rows": len(add_tr), "stream_val_rows": len(add_va),
                               "labeled_batches": len(labeled), "targets": ",".join(targets) or "-"})
            mlflow.log_dict({"train": D.describe(add_tr), "val": D.describe(add_va)}, "data/stream_added.json")
            model = E.fit(self.model_type, E.build(self.model_type, self.params, spw, mc["data"]["seed"]), tr, va)
            s_va = E.scores(model, va.X)
            thr = M.select_threshold(va.y, s_va, **mc["threshold"])
            mlflow.log_metrics({**M.flat(M.evaluate(va.y, s_va, va.label, thr), "val"), "threshold": thr,
                                "fit_time_s": time.time() - t0})
            info = T.log_model(self.model_type, model, self.features, thr, mc["data"]["artifacts_dir"],
                               {"feature_set": "all", "train_run_id": run.info.run_id, "retrain_step": step})
        del tr
        mv = R.register(info.model_uri, name, mc["registry"]["challenger_alias"],
                        tags={"model_type": self.model_type, "train_run_id": run.info.run_id, "retrain_step": step,
                              "retrain_day": day})
        log(f"Challenger v{mv.version} ({self.model_type}) ngưỡng {thr:.4f}, mục tiêu {targets} "
            f"({time.time() - t0:.0f}s)")
        return {"version": str(mv.version), "threshold": thr, "targets": targets, "day": day,
                "train_rows": int(len(base_tr) + len(add_tr)), "stream_rows": int(len(add_tr) + len(add_va)),
                "train_seconds": round(time.time() - t0, 1)}

    def compare(self, version, day, targets, promote):
        """compare.run_comparison trên test + holdout của các ngày <= day; promote nếu đạt và promote=True."""
        mc = self.sim_c["models"]
        holdouts = [S.processed_dir(self.cfg) / "test.parquet",
                    holdout_upto(S.processed_dir(self.cfg) / self.cfg["stream"]["holdout_file"], day, self.out)]
        mc_cmp = {**mc, "reports_dir": str(self.out / "compare")}
        rep = C.run_comparison(mc_cmp, str(version), None, [str(h) for h in holdouts], targets, promote=promote)
        R.setup(mc)
        failed = [c["check"] for c in rep["checks"] if not c["passed"]]
        log(f"So sánh challenger v{version} ({day}): "
            + ("NHẬN" if rep["accepted"] else f"GIỮ champion (không đạt: {failed})"))
        return {"accepted": rep["accepted"], "version": str(version), "champion": (rep.get("champion") or {}).get("version"),
                "failed_checks": failed, "notes": rep["notes"],
                "checks": [{k: c[k] for k in ("check", "passed", "challenger", "champion")} for c in rep["checks"]]}

    def __call__(self, labeled, day, step):
        t0 = time.time()
        tr = self.train(labeled, day, step)
        res = self.compare(tr["version"], day, tr["targets"], promote=True)
        return {**tr, **res, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------- vòng mô phỏng
class Simulator:
    """Vòng giám sát + retrain. Các bước nặng (nạp mô hình, dựng detector, retrain) được truyền vào để test được."""

    def __init__(self, cfg, model, detector_fn, baseline_fn, retrain_fn, load_fn, pusher=None):
        self.cfg, self.model = cfg, model
        self.detector_fn, self.baseline_fn, self.retrain_fn, self.load_fn = detector_fn, baseline_fn, retrain_fn, load_fn
        self.pusher = pusher
        self.min_gap = int(cfg["retrain_sim"]["min_batches_between"])

    def run(self, batches):
        delay, rc = self.cfg["labels"]["delay_batches"], self.cfg["retrain"]
        model, detector = self.model, self.detector_fn(self.model)
        baseline = self.baseline_fn(self.model)
        rows, pending, labeled, retrains = [], [], [], []
        cum = defaultdict(lambda: [0, 0])                               # từ lần quyết định gần nhất
        totals = defaultdict(lambda: [0, 0])                            # cả luồng, để so với không retrain
        last_decision = -10**9
        for step, b in enumerate(batches):
            s = np.asarray(model.score_fn(b.data.X), dtype=np.float64)
            pred = (s >= model.threshold).astype(np.int8)
            row = {"batch": b.id, "day": b.day, "rows": len(b), "model_version": model.version,
                   "n_attack": int(b.data.y.sum()), "alert_rate": float(pred.mean())}
            if detector is not None:
                row.update(detector.check(b.data.X, s))
            pending.append((b, s, model))

            if len(pending) > delay:                                    # nhãn của lô (step - delay) vừa đến
                lb, ls, lm = pending.pop(0)
                labeled.append(lb)
                for lab, v in M.per_label(lb.data.label, (ls >= lm.threshold).astype(np.int8)).items():
                    totals[lab][0] += v["support"]
                    totals[lab][1] += v["predicted_attack"]
                if lm.version == model.version:                          # chỉ cộng dồn nhãn của mô hình hiện hành
                    row.update(DR.evaluate_labeled(lb.data.y, ls, lb.data.label, lm.threshold, cum, baseline, rc))
                else:
                    res = M.evaluate(lb.data.y, ls, lb.data.label, lm.threshold)
                    row.update(recall=res["overall"]["recall"], fpr=res["overall"]["fpr"], retrain_trigger=False,
                               retrain_reasons=[], per_label={k: {"support": v["support"], "rate": v["rate"]}
                                                              for k, v in res["per_label"].items()})
                row["labeled_batch"] = lb.id
                row["labeled_model_version"] = lm.version

                if row["retrain_trigger"] and step - last_decision >= self.min_gap:
                    log(f"Kích hoạt retrain ở bước {step} (nhãn lô {lb.id}, {lb.day}): "
                        f"{'; '.join(row['retrain_reasons'])}")
                    res = self.retrain_fn(labeled, lb.day, step)
                    res.update(step=step, labeled_batch=lb.id, day=lb.day, reasons=row["retrain_reasons"],
                               champion_before=model.version)
                    retrains.append(res)
                    row["retrain"] = "accepted" if res["accepted"] else "rejected"
                    if res["accepted"]:
                        model = self.load_fn(res["version"])
                        detector = self.detector_fn(model)
                        baseline = self.baseline_fn(model)
                    cum = defaultdict(lambda: [0, 0])
                    last_decision = step
            row["retrain_total"] = len(retrains)
            row["promotion_total"] = sum(r["accepted"] for r in retrains)
            rows.append(row)
            if self.pusher is not None:
                self.pusher.push(row, row["model_version"])
            log(f"lô {b.id:3d} {b.day} v{row['model_version']} | cảnh báo {row['alert_rate']:.4f}"
                + (f" | drift {row['drift_share']:.2f}" if "drift_share" in row else "")
                + (f" | nhãn lô {row['labeled_batch']} (v{row['labeled_model_version']}): recall {row['recall']:.3f}"
                   if "labeled_batch" in row else "")
                + (f" | RETRAIN {row['retrain'].upper()}" if "retrain" in row else ""))
        totals = {k: {"support": n, "rate": hit / n} for k, (n, hit) in sorted(totals.items()) if n}
        return rows, retrains, totals


# ---------------------------------------------------------------------------------------------- báo cáo
def recovery(rows, label):
    """Recall theo lô của một lớp (khi nhãn đến), để thấy recall hồi phục sau retrain."""
    pts = [(r["labeled_batch"], r["per_label"][label]["rate"], r["per_label"][label]["support"])
           for r in rows if "per_label" in r and label in r["per_label"]]
    return pts


def compare_with_baseline(totals, baseline_report):
    """So recall cộng dồn của cả luồng (có retrain) với lần chạy giữ nguyên mô hình (drift.py)."""
    out = {}
    base = (baseline_report or {}).get("cumulative_by_label", {})
    for k, v in totals.items():
        out[k] = {"support": v["support"], "with_retrain": v["rate"],
                  "without_retrain": base.get(k, {}).get("rate")}
    return out


def plot(rows, retrains, labels, title, path):
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for i, lab in enumerate(labels):
        pts = recovery(rows, lab)
        if pts:
            x, y, _ = zip(*pts)
            ax[0].plot(x, y, marker="o", ms=3, lw=1, label=f"Recall {lab} (theo lô)", c=f"C{i}")
    df = pd.DataFrame(rows)
    lab = df.dropna(subset=["labeled_batch"]) if "labeled_batch" in df else df.iloc[:0]
    if len(lab):
        ax[1].plot(lab["labeled_batch"], lab["fpr"] * 100, marker=".", label="FPR (%)", c="C3")
    ax[1].plot(df["batch"], df["alert_rate"], marker=".", lw=1, label="Tỉ lệ cảnh báo Attack", c="C4")
    for r in retrains:
        for a in ax:
            a.axvline(r["labeled_batch"], c="green" if r["accepted"] else "grey", ls="-" if r["accepted"] else ":",
                      lw=1.5)
        ax[0].text(r["labeled_batch"], 1.04, f"v{r['version']}{'✓' if r['accepted'] else '✗'}", fontsize=8,
                   color="green" if r["accepted"] else "grey", transform=ax[0].get_xaxis_transform())
    ax[0].set(ylim=(-0.03, 1.03), ylabel="Recall")
    ax[0].set_title(title, pad=22)
    ax[1].set(xlabel="Lô", ylabel="Tỉ lệ")
    for a in ax:
        for x in df.groupby("day")["batch"].min().iloc[1:]:
            a.axvline(x - 0.5, c="lightgrey", lw=0.6)
        a.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    for day, x in df.groupby("day")["batch"].min().items():
        ax[1].text(x, 1.02, day[5:], transform=ax[1].get_xaxis_transform(), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="monitoring.yaml")
    ap.add_argument("--scenario", help="mặc định retrain_sim.scenario")
    ap.add_argument("--model", default="champion", help="phiên bản khởi đầu (số hoặc alias) trong registry thật")
    ap.add_argument("--skip-drift", action="store_true", help="bỏ kiểm tra drift (nhanh hơn ~5s mỗi lô)")
    ap.add_argument("--push-url", help="Pushgateway, vd http://localhost:9091")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = S.load_cfg(args.config, args.smoke)
    sim = cfg["retrain_sim"]
    scenario = args.scenario or sim["scenario"]
    sc = sim_cfg(cfg, sim)
    features = D.load_features(cfg["models"]["data"]["artifacts_dir"])
    out = Path(cfg["reports_dir"])
    work = Path(sim.get("work_dir", "data/interim/retrain_sim"))         # holdout theo ngày, báo cáo so sánh
    work.mkdir(parents=True, exist_ok=True)

    src, first = seed_registry(cfg, sc, args.model)
    model_type = (src.tags or {}).get("model_type", "xgb")
    assert model_type == sim["model"], f"Champion là {model_type}, retrain_sim.model là {sim['model']}"
    params = champion_params(cfg, src, model_type)
    log(f"Tham số retrain ({model_type}, lấy từ champion): {params}")
    model = DR.load_model(sc, "champion")
    baselines = {}

    def baseline_fn(m):
        if m.version not in baselines:
            baselines[m.version] = DR.baseline_on_test(sc, features, m)["overall"]["recall"]
            log(f"Mốc recall trên test của v{m.version}: {baselines[m.version]:.4f}")
        return baselines[m.version]

    detector_fn = (lambda m: None) if args.skip_drift else (lambda m: DR.build_detector(sc, features, m)[0])
    retrainer = Retrainer(cfg, sc, features, work, params, model_type, sim["stream_val_frac"])
    pusher = DR.make_pusher(cfg, args.push_url, {"scenario": f"retrain_{scenario}"})
    simulator = Simulator(cfg, model, detector_fn, baseline_fn, retrainer, lambda v: DR.load_model(sc, v), pusher)
    batches = S.scenario_batches(cfg, scenario, features)
    log(f"{scenario}: {len(batches)} lô; mô hình đầu v{model.version} (bản sao {src.version}), "
        f"registry mô phỏng {sc['models']['registry']['model_name']}")

    t0 = time.time()
    rows, retrains, totals = simulator.run(batches)        # mỗi lần retrain/so sánh là một run riêng trên MLflow

    tag = f"retrain_{scenario}_v{src.version}"
    base_path = out / f"{scenario}_v{src.version}.json"
    base = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else None
    new_labels = sorted({lab for r in retrains for lab in r["targets"]}) or \
        [k for k in totals if k != M.BENIGN]
    report = {"scenario": scenario, "source_model": {"name": cfg["models"]["registry"]["model_name"],
                                                     "version": str(src.version), "model_type": model_type},
              "sim_registry": sc["models"]["registry"]["model_name"], "params": params,
              "config": {k: cfg[k] for k in ("retrain_sim", "retrain", "labels", "stream")},
              "retrains": retrains, "final_champion": rows[-1]["model_version"] if rows else None,
              "cumulative_by_label": compare_with_baseline(totals, base),
              "recall_by_batch": {lab: recovery(rows, lab) for lab in new_labels},
              "seconds": round(time.time() - t0, 1), "batches": rows}
    (out / f"{tag}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float),
                                     encoding="utf-8")
    pd.DataFrame(rows).drop(columns=["per_label", "cum_recall", "top_columns", "retrain_reasons"],
                            errors="ignore").to_csv(out / f"{tag}.csv", index=False)
    plot(rows, retrains, new_labels, f"Retrain – {scenario} (bắt đầu từ v{src.version})", out / f"{tag}.png")
    R.setup(sc["models"])
    with mlflow.start_run(run_name=f"simulate-{scenario}-from-v{src.version}"):
        mlflow.set_tags({"stage": "simulation", "scenario": scenario, "source_version": src.version,
                         "final_champion": report["final_champion"]})
        mlflow.log_params({"scenario": scenario, "batches": len(batches), "skip_drift": args.skip_drift,
                           **{f"sim_{k}": v for k, v in sim.items()},
                           **{f"retrain_{k}": v for k, v in cfg["retrain"].items()}})
        for r in rows:
            mlflow.log_metrics({k: float(r[k]) for k in ("alert_rate", "recall", "fpr", "drift_share",
                                                          "retrain_total", "promotion_total")
                                if r.get(k) is not None and np.isfinite(float(r[k]))}, step=int(r["batch"]))
        for f in (f"{tag}.json", f"{tag}.csv", f"{tag}.png"):
            mlflow.log_artifact(str(out / f))
    log(f"Xong sau {time.time() - t0:.0f}s: {len(retrains)} lần retrain, "
        f"{sum(r['accepted'] for r in retrains)} lần promote; champion cuối v{report['final_champion']}")
    for k, v in report["cumulative_by_label"].items():
        log(f"  {k:28s} {v['support']:>9,} mẫu | recall có retrain {v['with_retrain']:.4f} | "
            f"không retrain {v['without_retrain'] if v['without_retrain'] is None else round(v['without_retrain'], 4)}")


if __name__ == "__main__":
    main()
