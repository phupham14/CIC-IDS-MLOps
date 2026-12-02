"""DAG ids_retrain: huấn luyện challenger, so sánh với champion, promote nếu đạt rồi báo API nạp lại.

train_challenger ──► compare ──► decide ─┬─► promote ──► reload_api ──► record_accepted
                                          └─► record_rejected
(bất kỳ bước nào lỗi) ──► record_failed

- train_challenger: XGBoost, tham số của champion, dữ liệu = train.parquet + mọi dòng đã có nhãn trong log của API
  (cửa sổ mở rộng; 10% mới nhất của mỗi (ngày, nhãn) vào val), đăng ký @challenger.
- compare: compare.run_comparison (tiêu chí promotion trong models.yaml) trên test + holdout của các ngày đã qua.
- record_*: ghi quyết định vào trạng thái giám sát (thời gian chờ; bị loại thì cần bằng chứng mới mới kích hoạt lại),
  đẩy ids_retrain_total / ids_promotion_total lên Pushgateway.
Được ids_monitoring kích hoạt; cũng chạy tay được từ giao diện Airflow.
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator
from airflow.utils.trigger_rule import TriggerRule

from ids_common import task_cmd, task_env, xcom_json

with DAG(
    dag_id="ids_retrain",
    description="Retrain challenger -> so sánh Champion–Challenger -> promote -> API reload",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ids", "retrain"],
) as dag:
    train = BashOperator(task_id="train_challenger", bash_command=task_cmd("train-challenger"),
                         execution_timeout=timedelta(hours=2))
    compare = BashOperator(task_id="compare", bash_command=task_cmd("compare"),
                           env=task_env("train_challenger"), append_env=True,
                           execution_timeout=timedelta(hours=1))
    decide = BranchPythonOperator(
        task_id="decide",
        python_callable=lambda ti: "promote" if xcom_json(ti, "compare").get("accepted") else "record_rejected",
    )
    promote = BashOperator(task_id="promote", bash_command=task_cmd("promote"), env=task_env("compare"),
                           append_env=True)
    reload_api = BashOperator(task_id="reload_api", bash_command=task_cmd("reload-api"))
    record_accepted = BashOperator(task_id="record_accepted", bash_command=task_cmd("record-decision"),
                                   env=task_env("compare"), append_env=True)
    record_rejected = BashOperator(task_id="record_rejected", bash_command=task_cmd("record-decision"),
                                   env=task_env("compare"), append_env=True)

    # bước nào lỗi: gỡ cờ "đang retrain" để ids_monitoring không bị kẹt, tính thời gian chờ như một lần quyết định
    record_failed = BashOperator(task_id="record_failed", trigger_rule=TriggerRule.ONE_FAILED,
                                 bash_command=task_cmd("record-decision"), env=task_env(value='{"failed": true}'),
                                 append_env=True)

    train >> compare >> decide
    decide >> promote >> reload_api >> record_accepted
    decide >> record_rejected
    [train, compare, decide, promote, reload_api, record_accepted, record_rejected] >> record_failed
