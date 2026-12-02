"""DAG ids_training: pipeline huấn luyện ban đầu (chạy tay), README giai đoạn 5.

preprocess ──► train ──► compare_promote ──► reload_api

- preprocess: bỏ qua nếu data/processed đã có (tiền xử lý từ CSV gốc mất nhiều thời gian).
- train: các mô hình trong conf "models" (mặc định xgb), đăng ký bản tốt nhất với @challenger.
- compare_promote: compare.py --promote (Champion–Challenger trên test.parquet).
- reload_api: API nạp champion mới.
Tham số khi chạy tay (Trigger DAG w/ config): {"models": "xgb,svm", "tune": false}
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

from ids_common import IDS_HOME, IDS_PY, module_cmd, task_cmd

with DAG(
    dag_id="ids_training",
    description="Tiền xử lý -> huấn luyện -> Champion–Challenger -> API reload",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    params={"models": "xgb", "tune": False},
    tags=["ids", "training"],
) as dag:
    preprocess = BashOperator(
        task_id="preprocess",
        bash_command=f"cd {IDS_HOME} && if [ -f data/processed/train.parquet ]; then "
                     f"echo 'data/processed da co, bo qua'; else PYTHONUTF8=1 {IDS_PY} -m src.data.preprocess; fi",
        execution_timeout=timedelta(hours=3),
    )
    train = BashOperator(
        task_id="train",
        bash_command=module_cmd("src.models.train --models {{ params.models }} --register"
                                "{{ ' --tune' if params.tune else '' }}"),
        execution_timeout=timedelta(hours=3),
    )
    compare_promote = BashOperator(task_id="compare_promote", bash_command=module_cmd("src.models.compare --promote"),
                                   execution_timeout=timedelta(hours=1))
    reload_api = BashOperator(task_id="reload_api", bash_command=task_cmd("reload-api"))

    preprocess >> train >> compare_promote >> reload_api
