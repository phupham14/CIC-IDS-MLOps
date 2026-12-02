# Airflow – điều phối giám sát và tái huấn luyện (TV4)

> Phạm vi: 3 DAG trong `pipelines/airflow/dags/`; mọi logic nằm ở `src/pipelines/tasks.py` (test bằng pytest).
> Giao tiếp với API / MLflow / Grafana: [INTERFACE.md](INTERFACE.md). Kịch bản drift: [monitoring.yaml](../monitoring.yaml).

## 1. Các DAG

| DAG | Lịch | Các bước |
|---|---|---|
| `ids_training` | chạy tay | `preprocess` (bỏ qua nếu đã có `data/processed`) → `train --register` → `compare --promote` → `reload_api` |
| `ids_monitoring` | mỗi `IDS_MONITOR_INTERVAL_MIN` phút (mặc định 2) | `monitor` → `needs_retrain` → kích hoạt `ids_retrain` |
| `ids_retrain` | do `ids_monitoring` kích hoạt (hoặc chạy tay) | `train_challenger` → `compare` → `decide` → `promote` → `reload_api` → `record_accepted`; hoặc `record_rejected`; bước nào lỗi → `record_failed` |

- **`monitor`:** một lượt `live.LiveMonitor`. Bước này đọc log dự đoán và nhãn mới của API, kiểm tra drift và hiệu năng, rồi đẩy chỉ số lên Pushgateway. Kích hoạt retrain khi đủ cả ba điều kiện:
  - champion đang thỏa điều kiện retrain (recall một lớp < 0,5 trên ≥ 30 mẫu có nhãn, hoặc recall tổng thể giảm > 0,1);
  - không có lần retrain nào đang chạy;
  - đã qua ≥ `pipeline.min_batches_between` lô kể từ lần quyết định trước.
- **Drift chỉ là cảnh báo**, không tự kích hoạt retrain (Kịch bản 2).
- **`train_challenger`:**
  - Model XGBoost dùng tham số của champion.
  - Dữ liệu = `train.parquet` (lấy mẫu `pipeline.max_train_rows` dòng) + **mọi dòng đã có nhãn trong log của API**. 10% mới nhất của mỗi nhóm (ngày, nhãn) được đưa vào val.
  - Model mới được đăng ký `@challenger` trên MLflow server.
- **`compare`:** `compare.run_comparison` trên `test.parquet` cộng holdout của các ngày đã qua, theo tiêu chí trong `models.yaml` (mục `promotion`).
- **`record_*`:** ghi quyết định vào `logs/monitoring/state.json` và đẩy `ids_retrain_total` / `ids_promotion_total`.
  - Nếu challenger bị loại: đặt lại số liệu cộng dồn, nên lần kích hoạt sau cần bằng chứng mới.
  - Nếu một bước lỗi: chỉ gỡ cờ "đang retrain". Một yêu cầu treo quá 3 giờ cũng tự hết hạn.

**Cách chạy code dự án:** Airflow gọi code dự án trong **venv riêng** của image (`$IDS_PY`, xem `deploy/docker/Dockerfile.airflow`), nên mlflow, xgboost và evidently không xung đột với thư viện của Airflow. Mỗi bước in **một dòng JSON cuối** để làm XCom; bước sau nhận JSON đó qua biến môi trường `IDS_INPUT`.

## 2. Chạy demo end-to-end

```bash
# 1. Bật toàn bộ (lần đầu build image Airflow ~10 phút, ~5,5 GB)
docker compose up -d --build
#    Máy đã có dịch vụ khác dùng cổng 5000/8000/8080 thì đổi cổng phía host, ví dụ:
#    MLFLOW_PORT=5050 API_PORT=8010 AIRFLOW_PORT=8089 docker compose up -d --build

# 2. Airflow: http://localhost:8080 (admin / admin). Bật và chạy ids_training để có @champion trên MLflow server
docker exec cic-ids-airflow bash -c "airflow dags unpause ids_training && airflow dags trigger ids_training"

# 3. Bật giám sát và retrain
docker exec cic-ids-airflow bash -c "airflow dags unpause ids_monitoring && airflow dags unpause ids_retrain"

# 4. Phát lại s1 vào API (từ máy host); nhãn đến trễ 1 lô được ghi vào logs/labels
python -m src.api.replay --scenario s1_new_attacks --api-url http://localhost:8000 --max-batches 16 --chunk-size 5000
python -m src.api.replay --scenario s1_new_attacks --api-url http://localhost:8000 --start-batch 16 --max-batches 34 --sleep 20
```

Theo dõi ở các nơi sau:
- **Airflow:** các lần chạy `ids_retrain` và quyết định nhận hay loại.
- **MLflow** (cổng 5000): experiment `cic-ids-pipeline` và các phiên bản trong registry.
- **Grafana** (cổng 3000): drift, recall và tỉ lệ cảnh báo; có đánh dấu thời điểm đổi model.

Chạy lại từ đầu:

```bash
docker compose down
rm -rf logs mlflow_server data/interim/pipeline
```

`docker compose down -v` xóa thêm database của Airflow và dữ liệu Grafana/Prometheus.

## 3. Kết quả chạy thử (2026-12-01, Docker Desktop, 16 lô rồi 34 lô của s1)

| Giờ (UTC) | Sự kiện |
|---|---|
| 01:54 | `monitor`: recall Web 0,015 (194 mẫu) → kích hoạt `ids_retrain` (lần này lỗi do thiếu thư mục holdout, đã sửa) |
| 03:06 | Challenger v3 **bị loại** (recall Slowloris 0,77 < 0,80 − 0,02) → `record_rejected`, đặt lại số liệu cộng dồn |
| 06:40 | Sau 47 mẫu Web mới (recall 0,021) → kích hoạt lại; `monitor` không kích hoạt thêm trong lúc retrain chạy |
| 06:49 | Challenger v4 **đạt** → `@champion = v4`, v1 thành `@previous`; API đổi sang v4 (`ids_model_version = 4`) |

Mỗi lần retrain mất khoảng 5–8 phút: train trên 770 nghìn dòng mất khoảng 90 giây, phần còn lại là so sánh trên holdout.
