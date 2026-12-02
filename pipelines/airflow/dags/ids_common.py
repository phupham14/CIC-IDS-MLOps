"""Dùng chung cho các DAG: lệnh gọi code dự án trong venv riêng (IDS_PY), đọc JSON từ XCom.

Code dự án (mlflow, xgboost, evidently...) chạy trong venv riêng của image Airflow để không đụng thư viện của
Airflow; mỗi bước là `python -m src.pipelines.tasks <lệnh>`, dòng JSON cuối cùng được BashOperator đẩy vào XCom.
"""
import json
import os

IDS_HOME = os.environ.get("IDS_HOME", "/opt/ids")
IDS_PY = os.environ.get("IDS_PY", "python")


def task_cmd(command):
    """Lệnh bash cho một bước của src.pipelines.tasks. JSON đầu vào đi qua biến môi trường IDS_INPUT (task_env),
    không qua dòng lệnh: JSON có thể chứa dấu nháy làm hỏng lệnh bash."""
    return f"cd {IDS_HOME} && PYTHONUTF8=1 {IDS_PY} -m src.pipelines.tasks {command}"


def task_env(input_task=None, value=None):
    """env cho BashOperator (append_env=True): IDS_INPUT = XCom của input_task, hoặc một giá trị cố định."""
    if input_task:
        return {"IDS_INPUT": f"{{{{ ti.xcom_pull(task_ids='{input_task}') }}}}"}
    return {"IDS_INPUT": value} if value is not None else {}


def module_cmd(module_args):
    return f"cd {IDS_HOME} && PYTHONUTF8=1 {IDS_PY} -m {module_args}"


def xcom_json(ti, task_id):
    raw = ti.xcom_pull(task_ids=task_id)
    return json.loads(raw) if raw else {}
