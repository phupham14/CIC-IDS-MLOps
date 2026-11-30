"""Test src/monitoring/simulate.py trên dữ liệu tổng hợp; retrain/so sánh được thay bằng hàm giả (không cần MLflow)."""
import numpy as np
import pandas as pd
import pytest

from src.monitoring import scenarios as S
from src.monitoring import simulate as SIM
from tests.monitoring.test_monitoring import FEATURES, make_production

CFG = {"labels": {"delay_batches": 1},
       "retrain": {"min_support": 30, "min_class_recall": 0.5, "max_recall_drop": 0.1},
       "retrain_sim": {"min_batches_between": 2, "stream_val_frac": 0.1}}


class Model:
    """Mô hình giả: phát hiện đúng các lớp trong `knows`, bỏ sót lớp khác."""

    def __init__(self, version, knows, labels_by_row):
        self.version, self.threshold, self.knows, self.lab = str(version), 0.5, set(knows), labels_by_row

    def score_fn(self, X):
        return np.array([0.9 if self.lab[i] in self.knows else 0.1 for i in X.index], dtype=np.float64)


@pytest.fixture()
def batches():
    df = make_production(n_per_day=3000, seed=3)                       # 22/02 Web, 28/02 Infiltration, 02/03 Bot
    stream, _ = S.split_holdout(S.select(df, {}), 0.0)
    bs = S.make_batches(stream, FEATURES, batch_size=500)
    # đánh chỉ số X theo vị trí toàn cục để mô hình giả tra được nhãn
    labels, start = {}, 0
    for b in bs:
        b.data.X.index = range(start, start + len(b))
        labels.update(dict(zip(b.data.X.index, b.data.label)))
        start += len(b)
    return bs, labels


def run(batches, labels, accept):
    calls = []

    def retrain_fn(labeled, day, step):
        seen = {str(x) for b in labeled for x in b.data.label} - {"Benign"}
        calls.append({"step": step, "day": day, "n_labeled": len(labeled), "seen": seen})
        return {"accepted": accept, "version": str(len(calls) + 1), "targets": sorted(seen), "failed_checks": []}

    loads = []

    def load_fn(v):
        loads.append(v)
        return Model(v, calls[-1]["seen"], labels)

    sim = SIM.Simulator(CFG, Model(1, [], labels), lambda m: None, lambda m: 0.99, retrain_fn, load_fn)
    rows, retrains, totals = sim.run(batches)
    return rows, retrains, totals, calls, loads


def test_promoted_model_recovers_recall_and_only_uses_labeled_batches(batches):
    bs, labels = batches
    rows, retrains, totals, calls, loads = run(bs, labels, accept=True)
    assert len(rows) == len(bs)
    first = calls[0]
    assert first["day"] == "2018-02-22" and first["seen"] == {"Web Attack"}
    assert first["n_labeled"] == first["step"]                          # chỉ các lô đã có nhãn (trễ 1 lô)
    assert [r["day"] for r in retrains] == ["2018-02-22", "2018-02-28", "2018-03-02"]  # mỗi loại tấn công mới một lần
    assert loads == ["2", "3", "4"] and rows[-1]["model_version"] == "4"
    assert rows[-1]["retrain_total"] == 3 and rows[-1]["promotion_total"] == 3
    # sau khi promote, các lô Web Attack về sau được phát hiện; tổng thể recall cao hơn hẳn mô hình ban đầu (0)
    assert totals["Web Attack"]["rate"] > 0.5 and totals["Bot"]["rate"] > 0.5
    steps = [r["step"] for r in retrains]
    assert all(b - a >= CFG["retrain_sim"]["min_batches_between"] for a, b in zip(steps, steps[1:]))


def test_rejected_retrain_keeps_champion_and_waits_for_new_evidence(batches):
    bs, labels = batches
    rows, retrains, totals, calls, loads = run(bs, labels, accept=False)
    assert loads == [] and {r["model_version"] for r in rows} == {"1"}
    assert all(not r["accepted"] for r in retrains)
    steps = [r["step"] for r in retrains]
    assert len(steps) >= 2 and all(b - a >= CFG["retrain_sim"]["min_batches_between"] for a, b in zip(steps, steps[1:]))
    assert totals["Web Attack"]["rate"] == 0.0


def test_split_stream_puts_latest_tenth_of_each_day_label_group_in_val(batches):
    bs, _ = batches
    tr, va = SIM.split_stream(bs[:10], 0.1)
    assert len(tr) + len(va) == sum(len(b) for b in bs[:10])
    allx = SIM.concat([b.data for b in bs[:10]])
    for lab in set(allx.label):
        n = int((allx.label == lab).sum())
        assert int((va.label == lab).sum()) == round(n * 0.1)


def test_new_attack_labels_and_holdout_upto(tmp_path):
    assert SIM.new_attack_labels(["Benign", "Bot", "DDoS", "Bot"], {"Benign", "DDoS"}) == ["Bot"]
    df = pd.DataFrame({"meta_day": ["2018-02-22", "2018-02-28", "2018-03-02"], "x": [1, 2, 3]})
    src = tmp_path / "h.parquet"
    df.to_parquet(src, index=False)
    out = SIM.holdout_upto(src, "2018-02-28", tmp_path)
    assert pd.read_parquet(out)["meta_day"].tolist() == ["2018-02-22", "2018-02-28"]


def test_sim_cfg_never_points_at_the_real_registry():
    cfg = {"models": {"registry": {"model_name": "cic-ids-binary"},
                      "mlflow": {"experiment": "a", "compare_experiment": "b"}}}
    sc = SIM.sim_cfg(cfg, {"registry_name": "cic-ids-binary-sim", "experiment": "sim"})
    assert sc["models"]["registry"]["model_name"] == "cic-ids-binary-sim"
    assert cfg["models"]["registry"]["model_name"] == "cic-ids-binary"           # bản gốc không đổi
    with pytest.raises(AssertionError):
        SIM.sim_cfg(cfg, {"registry_name": "cic-ids-binary", "experiment": "sim"})
