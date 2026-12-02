"""Test src/pipelines/tasks.py (các bước của DAG Airflow) không cần Airflow/MLflow."""
import json
import threading
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.api.replay import write_label_batch
from src.pipelines import tasks as T
from tests.monitoring.test_live import FEATURES, write_log


def test_should_retrain_needs_active_trigger_no_pending_request_and_gap():
    st = {"next_batch": 20, "trigger": {"3": {"active": True, "reasons": ["recall[Bot] = 0.000 < 0.5"]}}}
    assert T.should_retrain(st, "3", 5) == (True, "recall[Bot] = 0.000 < 0.5")
    assert not T.should_retrain(st, "4", 5)[0]                              # điều kiện thuộc phiên bản khác
    st["pipeline"].update(retrain_requested=True, requested_at={"epoch": time.time()})
    assert not T.should_retrain(st, "3", 5)[0]
    st["pipeline"].update(retrain_requested=False, last_decision_batch=17)
    assert "chưa đủ" in T.should_retrain(st, "3", 5)[1]
    st["pipeline"]["last_decision_batch"] = 15
    assert T.should_retrain(st, "3", 5)[0]


def test_state_lock_is_exclusive(tmp_path):
    order = []

    def worker(name):
        with T.state_lock(tmp_path, timeout=10):
            order.append(f"{name}-in")
            time.sleep(0.3)
            order.append(f"{name}-out")

    ts = [threading.Thread(target=worker, args=(n,)) for n in "ab"]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert order[1].endswith("-out") and order[3].endswith("-out")          # không xen kẽ
    assert not (tmp_path / ".lock").exists()


def test_record_decision_resets_evidence_on_reject_and_counts(tmp_path, monkeypatch):
    monkeypatch.delenv("PUSHGATEWAY_URL", raising=False)
    cfg = {"live": {"state_dir": str(tmp_path)}, "push": {"url": None}}
    T.write_state(tmp_path, {"next_batch": 40, "cum": {"3": {"Bot": [100, 0]}},
                             "trigger": {"3": {"active": True}}, "pipeline": {
                                 "last_decision_batch": None, "retrain_requested": True, "retrain_total": 0,
                                 "promotion_total": 0, "failures": {}, "decisions": []}})
    rejected = {"accepted": False, "version": "4", "champion": "3", "targets": ["Bot", "Infiltration"],
                "failed_checks": ["recall[Web Attack]"]}
    out = T.cmd_record(cfg, FEATURES, Namespace(input=json.dumps(rejected), push_url=None))
    st = T.read_state(tmp_path)
    assert out == {"accepted": False, "retrain_total": 1, "promotion_total": 0,
                   "failures": {"Bot": 1, "Infiltration": 1}}
    assert st["cum"]["3"] == {} and not st["trigger"]["3"]["active"]        # cần bằng chứng mới
    assert st["pipeline"]["last_decision_batch"] == 40 and not st["pipeline"]["retrain_requested"]

    out = T.cmd_record(cfg, FEATURES, Namespace(input=json.dumps({**rejected, "accepted": True}), push_url=None))
    assert out["retrain_total"] == 2 and out["promotion_total"] == 1
    assert len(T.read_state(tmp_path)["pipeline"]["decisions"]) == 2


def test_labeled_from_logs_joins_labels_and_cuts_one_batch_per_day(tmp_path):
    ids1, lab1 = write_log(tmp_path / "pred", "2018-02-22", 0, 300, attack_every=10)
    ids2, lab2 = write_log(tmp_path / "pred", "2018-02-23", 0, 200, attack_every=5, seed=1)
    write_label_batch(tmp_path / "labels", 0, "2018-02-22", ids1, lab1)
    write_label_batch(tmp_path / "labels", 1, "2018-02-23", ids2[:150], lab2[:150])   # 50 dòng chưa có nhãn
    cfg = {"live": {"predictions_dir": str(tmp_path / "pred"), "labels_dir": str(tmp_path / "labels")}}
    batches = T.labeled_from_logs(cfg, FEATURES)
    assert [(b.day, len(b)) for b in batches] == [("2018-02-22", 300), ("2018-02-23", 150)]
    b = batches[0]
    assert list(b.data.X.columns) == FEATURES and b.data.X.dtypes.eq(np.float32).all()
    assert int(b.data.y.sum()) == 30 and set(b.data.label) == {"Benign", "Bot"}
    assert (pd.Series(b.time).diff().dropna() >= pd.Timedelta(0)).all()
    assert T.labeled_from_logs({"live": {"predictions_dir": str(tmp_path / "x"),
                                         "labels_dir": str(tmp_path / "y")}}, FEATURES) == []


def test_dags_load_without_errors():
    pytest.importorskip("airflow")
    from airflow.models import DagBag
    bag = DagBag(str(Path("pipelines/airflow/dags")), include_examples=False)
    assert not bag.import_errors, bag.import_errors
    assert {"ids_monitoring", "ids_retrain", "ids_training"} <= set(bag.dag_ids)
    retrain = bag.get_dag("ids_retrain")
    assert retrain.get_task("decide").downstream_task_ids == {"promote", "record_rejected"}


def test_failed_retrain_clears_flag_and_stale_request_expires(tmp_path, monkeypatch):
    monkeypatch.delenv("PUSHGATEWAY_URL", raising=False)
    cfg = {"live": {"state_dir": str(tmp_path)}, "push": {"url": None}}
    st = {"next_batch": 30, "trigger": {"3": {"active": True, "reasons": ["x"]}}}
    T.pipeline_state(st).update(retrain_requested=True, requested_at={"epoch": 1000.0})
    assert not T.should_retrain(st, "3", 5, now=1000.0 + 60)[0]            # đang chờ DAG retrain
    assert T.should_retrain(st, "3", 5, now=1000.0 + 4 * 3600)[0]          # treo quá 3 giờ: cho kích hoạt lại

    T.write_state(tmp_path, st)
    out = T.cmd_record(cfg, FEATURES, Namespace(input='{"failed": true}', push_url=None))
    s = T.read_state(tmp_path)
    assert out["failed"] and out["retrain_total"] == 0
    assert not s["pipeline"]["retrain_requested"] and s["pipeline"]["last_decision_batch"] == 30
    assert s["trigger"]["3"]["active"]                                      # lỗi kỹ thuật không xóa bằng chứng
