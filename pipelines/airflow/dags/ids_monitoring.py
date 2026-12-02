"""DAG ids_monitoring: giám sát định kỳ từ log của API, kích hoạt ids_retrain khi cần.

monitor ──► needs_retrain? ──(có)──► trigger_retrain (ids_retrain)

monitor: một lượt live.LiveMonitor (đọc log dự đoán/nhãn mới, drift, hiệu năng, đẩy chỉ số lên Pushgateway) và
quyết định retrain: champion đang có điều kiện kích hoạt (recall lớp < ngưỡng khi nhãn đến), không có lần retrain
nào đang chờ, đủ pipeline.min_batches_between lô kể từ lần quyết định trước. Drift chỉ là cảnh báo (Kịch bản 2).
Chu kỳ: biến môi trường IDS_MONITOR_INTERVAL_MIN (mặc định 2 phút cho demo).
"""
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

from ids_common import task_cmd, xcom_json

with DAG(
    dag_id="ids_monitoring",
    description="Giám sát drift + hiệu năng từ log API; kích hoạt retrain theo điều kiện recall",
    schedule=timedelta(minutes=int(os.environ.get("IDS_MONITOR_INTERVAL_MIN", "2"))),
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=30)},
    tags=["ids", "monitoring"],
) as dag:
    monitor = BashOperator(task_id="monitor", bash_command=task_cmd("monitor"),
                           execution_timeout=timedelta(minutes=30))

    needs_retrain = ShortCircuitOperator(
        task_id="needs_retrain",
        python_callable=lambda ti: bool(xcom_json(ti, "monitor").get("trigger")),
    )

    trigger_retrain = TriggerDagRunOperator(
        task_id="trigger_retrain",
        trigger_dag_id="ids_retrain",
        conf={"reason": "{{ ti.xcom_pull(task_ids='monitor') }}"},
        wait_for_completion=False,
    )

    monitor >> needs_retrain >> trigger_retrain
