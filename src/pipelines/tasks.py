"""Các bước của DAG Airflow (pipelines/airflow/dags), mỗi bước là một lệnh CLI in ra MỘT dòng JSON cuối cùng.

Airflow gọi bằng BashOperator trong venv riêng của dự án; dòng JSON cuối được đẩy vào XCom để bước sau đọc.
Toàn bộ logic ở đây (không import Airflow), nên test được bằng pytest.

  monitor          một lượt live.LiveMonitor (đọc log API, drift, nhãn trễ, push Grafana) + quyết định có cần retrain
  train-challenger huấn luyện challenger trên train + mọi dữ liệu đã có nhãn trong log API, đăng ký @challenger
  compare          challenger vs @champion trên test + holdout của các ngày đã qua (không promote)
  promote          chuyển @champion sang challenger (cũ thành @previous)
  reload-api       POST /reload để API nạp ngay champion mới
  record-decision  ghi kết quả vào trạng thái giám sát (thời gian chờ, đặt lại số liệu cộng dồn, đếm thất bại)

Trạng thái dùng chung với live.py nằm ở live.state_dir (logs/monitoring); mọi bước ghi trạng thái đều giữ khóa file.
Chạy tay: python -m src.pipelines.tasks monitor
"""
import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import data as D
from src.models import registry as R
from src.models.train import log
from src.monitoring import drift as DR
from src.monitoring import live as L
from src.monitoring import scenarios as S
from src.monitoring import simulate as SIM


# ---------------------------------------------------------------------------------------------- trạng thái
@contextmanager
def state_lock(state_dir, timeout=600.0):
    """Khóa file đơn giản (O_EXCL) để bước giám sát và bước ghi quyết định không ghi đè state.json của nhau."""
    path = Path(state_dir) / ".lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - t0 > timeout:
                raise TimeoutError(f"Không lấy được khóa {path} sau {timeout:.0f}s (xóa file nếu tiến trình cũ đã chết)")
            time.sleep(1.0)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def read_state(state_dir):
    p = Path(state_dir) / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def write_state(state_dir, state):
    tmp = Path(state_dir) / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(Path(state_dir) / "state.json")


def pipeline_state(state):
    return state.setdefault("pipeline", {"last_decision_batch": None, "retrain_requested": False,
                                         "retrain_total": 0, "promotion_total": 0, "failures": {},
                                         "decisions": []})


def should_retrain(state, champion, min_gap, stale_sec=3 * 3600, now=None):
    """Có kích hoạt retrain không: champion đang có điều kiện kích hoạt, chưa có yêu cầu đang chờ, đủ thời gian chờ.

    Yêu cầu treo quá stale_sec (DAG retrain chết giữa chừng, không kịp ghi kết quả) được coi như đã hết hạn."""
    p = pipeline_state(state)
    trig = (state.get("trigger") or {}).get(str(champion)) or {}
    if not trig.get("active"):
        return False, "không có điều kiện kích hoạt"
    since = (now or time.time()) - (p.get("requested_at") or {}).get("epoch", 0)
    if p["retrain_requested"] and since < stale_sec:
        return False, "đang có một lần retrain chưa xong"
    last = p["last_decision_batch"]
    if last is not None and state.get("next_batch", 0) - last < min_gap:
        return False, f"chưa đủ {min_gap} lô kể từ lần quyết định trước (lô {last})"
    return True, "; ".join(trig.get("reasons") or [])


# ---------------------------------------------------------------------------------------------- context lưu đĩa
def cached_context(cfg, features, cache_dir):
    """ModelContext theo phiên bản, lưu xuống đĩa: mỗi lượt DAG là một tiến trình mới, không dựng lại detector
    (hiệu chỉnh trên val + chấm test mất ~1-2 phút). Lưu reference, điểm reference, ngưỡng từng cột, mốc recall."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    def build(version):
        d = cache / f"v{version}"
        ref_path = cache / "reference.parquet"
        if (d / "context.json").exists() and ref_path.exists():
            meta = json.loads((d / "context.json").read_text(encoding="utf-8"))
            det = DR.DriftDetector(pd.read_parquet(ref_path), np.load(d / "ref_scores.npy"), cfg["drift"])
            det.thresholds, det.calibrated = np.asarray(meta["column_thresholds"]), meta["calibrated"]
            return L.ModelContext(det, meta["threshold"], meta["baseline_recall"])
        model = DR.load_model(cfg, version)
        log(f"Dựng context giám sát cho v{model.version} (lần đầu, sẽ lưu vào {d})")
        ref = S.reference(cfg, features)
        ref.X.to_parquet(ref_path, index=False)
        scores = np.asarray(model.score_fn(ref.X), dtype=np.float64)
        det = DR.DriftDetector(ref.X, scores, cfg["drift"])
        c = cfg["calibration"]
        det.calibrate(S.calibration_batches(cfg, features), model.score_fn, c["quantile"], c["min_threshold"])
        baseline = DR.baseline_on_test(cfg, features, model)["overall"]["recall"]
        d.mkdir(exist_ok=True)
        np.save(d / "ref_scores.npy", scores)
        (d / "context.json").write_text(json.dumps({"threshold": model.threshold, "baseline_recall": baseline,
                                                    "calibrated": True,
                                                    "column_thresholds": det.thresholds.tolist()}), encoding="utf-8")
        return L.ModelContext(det, model.threshold, baseline)

    return build


# ---------------------------------------------------------------------------------------------- dữ liệu có nhãn
def labeled_from_logs(cfg, features):
    """Mọi dòng trong log dự đoán của API đã có nhãn (ghép theo request_id), cắt theo ngày thành các Batch."""
    live = cfg["live"]
    pred_files = sorted(Path(live["predictions_dir"]).glob("date=*/*.parquet"))
    label_files = sorted(Path(live["labels_dir"]).glob("date=*/*.parquet"))
    if not pred_files or not label_files:
        return []
    labels = pd.concat([pd.read_parquet(p, columns=["request_id", "Label"]) for p in label_files], ignore_index=True)
    labels = labels.drop_duplicates("request_id", keep="last")
    preds = pd.concat([pd.read_parquet(p, columns=["request_id", "timestamp"] + features) for p in pred_files],
                      ignore_index=True)
    df = preds.merge(labels, on="request_id", how="inner")
    if df.empty:
        return []
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
    df = df.assign(meta_time=ts, meta_day=ts.dt.strftime("%Y-%m-%d"), Label=df["Label"].astype(str))
    df["y_binary"] = (df["Label"] != "Benign").astype(np.int8)
    df[features] = df[features].astype(np.float32)
    df = df.sort_values(["meta_day", "meta_time"], kind="stable", ignore_index=True)
    return S.make_batches(df[features + S.META_COLS], features, batch_size=10**9)    # một Batch mỗi ngày


def retrainer(cfg, features):
    p = cfg["pipeline"]
    name = cfg["models"]["registry"]["model_name"]
    champ = R.get_version(name, cfg["models"]["registry"]["champion_alias"])
    assert champ is not None, f"Chưa có @champion của {name} trên {R.mlflow.get_tracking_uri()}"
    model_type = (champ.tags or {}).get("model_type", "xgb")
    params = SIM.champion_params(cfg, champ, model_type)
    return SIM.Retrainer(cfg, cfg, features, p["work_dir"], params, model_type, p["stream_val_frac"],
                         p.get("max_train_rows"), run_prefix="airflow-retrain")


# ---------------------------------------------------------------------------------------------- các bước
def cmd_monitor(cfg, features, args):
    state_dir = cfg["live"]["state_dir"]
    name = cfg["models"]["registry"]["model_name"]
    champ = R.get_version(name, cfg["models"]["registry"]["champion_alias"])
    with state_lock(state_dir):
        pusher = DR.make_pusher(cfg, args.push_url, {"scenario": "live"})
        mon = L.LiveMonitor(cfg, features, cached_context(cfg, features, Path(state_dir) / "contexts"), pusher)
        rows = mon.tick(final=args.final)
        state = mon.state
        p = pipeline_state(state)
        ok, why = should_retrain(state, champ.version if champ else None, cfg["pipeline"]["min_batches_between"])
        trig = (state.get("trigger") or {}).get(str(champ.version) if champ else "", {})
        if ok:
            p["retrain_requested"] = True
            p["requested_at"] = {"batch": state.get("next_batch"), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "epoch": time.time(),
                                 "reasons": trig.get("reasons"), "day": trig.get("day")}
        write_state(state_dir, state)
    return {"batches": sum(r["type"] == "batch" for r in rows), "labeled": sum(r["type"] == "labels" for r in rows),
            "champion": champ.version if champ else None, "trigger": ok, "reason": why, "day": trig.get("day")}


def cmd_train(cfg, features, args):
    labeled = labeled_from_logs(cfg, features)
    assert labeled, "Chưa có dữ liệu có nhãn trong log của API (logs/predictions + logs/labels)"
    day = max(b.day for b in labeled)
    step = read_state(cfg["live"]["state_dir"]).get("next_batch", 0)
    log(f"Dữ liệu có nhãn từ log API: {sum(len(b) for b in labeled):,} dòng, {len(labeled)} ngày (đến {day})")
    return retrainer(cfg, features).train(labeled, day, step)


def cmd_compare(cfg, features, args):
    t = json.loads(args.input)
    res = retrainer(cfg, features).compare(t["version"], t["day"], t["targets"], promote=False)
    return {**res, "targets": t["targets"], "day": t["day"]}                # record-decision đếm thất bại theo lớp


def cmd_promote(cfg, features, args):
    reg = cfg["models"]["registry"]
    v = json.loads(args.input)["version"]
    old = R.promote(reg["model_name"], v, reg, tags={"promoted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                     "promoted_by": "airflow"})
    log(f"@{reg['champion_alias']} -> v{v}" + (f" (cũ v{old} -> @{reg['previous_alias']})" if old else ""))
    return {"champion": str(v), "previous": old}


def cmd_reload(cfg, features, args):
    import httpx
    url = (os.environ.get("API_URL") or cfg["pipeline"]["api_url"]).rstrip("/")
    try:
        r = httpx.post(f"{url}/reload", timeout=120.0)
        r.raise_for_status()
        return {"ok": True, **r.json()}
    except httpx.HTTPError as exc:                  # API tắt: model mới vẫn được nạp ở lần kiểm tra định kỳ sau
        log(f"Không gọi được {url}/reload: {exc}")
        return {"ok": False, "error": str(exc)}


def cmd_record(cfg, features, args):
    """Ghi quyết định; bị loại thì đặt lại số liệu cộng dồn của champion để lần sau cần bằng chứng mới."""
    d = json.loads(args.input) if args.input else {}
    accepted = bool(d.get("accepted"))
    state_dir = cfg["live"]["state_dir"]
    with state_lock(state_dir):
        state = read_state(state_dir)
        p = pipeline_state(state)
        champ = str(d.get("champion")) if d.get("champion") is not None else None
        p["retrain_requested"] = False
        p["last_decision_batch"] = state.get("next_batch", 0)
        if d.get("failed"):                         # một bước của DAG lỗi: chỉ gỡ cờ, tính thời gian chờ, ghi lại
            p["decisions"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "batch": state.get("next_batch"),
                                   "failed": True})
            write_state(state_dir, state)
            return {"failed": True, "retrain_total": p["retrain_total"], "promotion_total": p["promotion_total"]}
        p["retrain_total"] += 1
        p["promotion_total"] += int(accepted)
        if not accepted:
            for lab in d.get("targets") or []:
                p["failures"][lab] = p["failures"].get(lab, 0) + 1
            if champ is not None:
                state.setdefault("cum", {})[champ] = {}
                state.setdefault("trigger", {})[champ] = {"active": False, "reasons": [], "reset": True}
        p["decisions"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "batch": state.get("next_batch"),
                               "challenger": d.get("version"), "champion_before": champ, "accepted": accepted,
                               "failed_checks": d.get("failed_checks")})
        write_state(state_dir, state)
    pusher = DR.make_pusher(cfg, args.push_url, {"scenario": "live"})
    if pusher is not None:
        version = str(d.get("version")) if accepted else (champ or "unknown")
        pusher.push({"retrain_total": p["retrain_total"], "promotion_total": p["promotion_total"]}, version)
    return {"accepted": accepted, "retrain_total": p["retrain_total"], "promotion_total": p["promotion_total"],
            "failures": p["failures"]}


COMMANDS = {"monitor": cmd_monitor, "train-challenger": cmd_train, "compare": cmd_compare, "promote": cmd_promote,
            "reload-api": cmd_reload, "record-decision": cmd_record}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--config", default="monitoring.yaml")
    ap.add_argument("--input", help="JSON của bước trước (XCom); mặc định biến môi trường IDS_INPUT")
    ap.add_argument("--push-url", help="Pushgateway (mặc định PUSHGATEWAY_URL / push.url)")
    ap.add_argument("--final", action="store_true", help="monitor: cắt cả phần chưa đủ một lô")
    args = ap.parse_args(argv)
    if args.input is None and os.environ.get("IDS_INPUT"):                 # Airflow truyền JSON qua biến môi trường
        args.input = os.environ["IDS_INPUT"]
    cfg = S.load_cfg(args.config)
    R.setup(cfg["models"], cfg["pipeline"]["experiment"])
    features = D.load_features(cfg["models"]["data"]["artifacts_dir"])
    out = COMMANDS[args.command](cfg, features, args)
    sys.stdout.flush()
    print(json.dumps(out, ensure_ascii=True, default=str), flush=True)      # dòng cuối: XCom của BashOperator


if __name__ == "__main__":
    main()
