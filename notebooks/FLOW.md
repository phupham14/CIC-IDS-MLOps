# Luồng hoạt động của hệ thống

> Mô tả hệ thống **như đã triển khai** trên `main`.
> Tài liệu chi tiết từng phần:
> - Dữ liệu: [DATA.md](DATA.md), [QUYET_DINH.md](QUYET_DINH.md)
> - Mô hình: [MODEL.md](MODEL.md)
> - API và Docker: [SERVING.md](SERVING.md)
> - Giao tiếp giữa các phần: [INTERFACE.md](INTERFACE.md)
> - Airflow: [AIRFLOW.md](AIRFLOW.md)
>
> Tham số nằm trong [params.yaml](../params.yaml), [models.yaml](../models.yaml) và [monitoring.yaml](../monitoring.yaml).

## Mục lục

1. [Kiến trúc thành phần](#1-kiến-trúc-thành-phần)
2. [Luồng vận hành theo thời gian](#2-luồng-vận-hành-theo-thời-gian)
3. [Quyết định tái huấn luyện](#3-quyết-định-tái-huấn-luyện)
4. [Hai chế độ chạy: thực nghiệm offline và vận hành](#4-hai-chế-độ-chạy-thực-nghiệm-offline-và-vận-hành)

---

## 1. Kiến trúc thành phần

```mermaid
flowchart TB
    subgraph OFF["1 · Dữ liệu và huấn luyện ban đầu"]
        direction LR
        RAW[("CSE-CIC-IDS2018<br/>CSV gốc")] --> PREP["preprocess.py<br/>làm sạch · chia theo thời gian"] --> PROC[("data/processed<br/>train · val · test · production_sim")]
        PROC --> DTRAIN["Airflow: ids_training<br/>train · compare · promote"]
    end

    subgraph MLF["2 · MLflow server"]
        direction LR
        TRACK["Tracking<br/>params · metrics · artifacts"]
        REG["Model Registry<br/>@champion · @challenger · @previous"]
    end

    subgraph SRV["3 · Phục vụ"]
        direction LR
        CLIENT(["Client / replay.py"]) -->|luồng mạng| API["FastAPI<br/>/predict/batch · /reload · /metrics"]
        API -->|Benign / Attack| CLIENT
    end

    LOGS[("4 · Volume logs/<br/>predictions: features · score · model_version<br/>labels: nhãn đến trễ 1 lô<br/>monitoring: trạng thái giám sát")]

    subgraph LOOP["5 · Vòng giám sát và tái huấn luyện (Airflow)"]
        direction LR
        DMON["ids_monitoring<br/>mỗi 2 phút: drift + recall"] -->|recall giảm| DRET["ids_retrain<br/>challenger → so sánh → promote"]
    end

    subgraph OBS["6 · Quan sát"]
        direction LR
        PGW["Pushgateway"] --> PROM["Prometheus"] --> GRAF["Grafana<br/>dashboard · cảnh báo"]
    end

    DTRAIN -->|đăng ký · promote| REG
    DTRAIN -. log .-> TRACK
    REG -->|nạp @champion| API
    API -->|ghi log theo đợt| LOGS
    CLIENT -->|nhãn| LOGS
    LOGS --> DMON
    LOGS --> DRET
    PROC -.->|train gốc · holdout| DRET
    DMON -->|ids_drift_share · ids_recall …| PGW
    API -->|requests · latency · model_version| PROM
    DRET -->|challenger · promote| REG
    DRET -. log .-> TRACK
    DRET -->|POST /reload| API
```

| Thành phần | Mã nguồn | Vai trò |
|---|---|---|
| Tiền xử lý | `src/data/preprocess.py` | CSV gốc thành Parquet. Chia 80/10/10 theo thời gian trong từng (ngày, nhãn); các ngày 22/02–02/03 thành `production_sim` (có tấn công mới) |
| Huấn luyện | `src/models/train.py`, `compare.py`, `registry.py` | XGBoost/SVM…, ngưỡng chọn trên val. Champion–Challenger theo `models.yaml` (mục `promotion`) |
| API | `src/api/app.py`, `logger.py` | Nạp `@champion` (tự kiểm tra mỗi 60 giây hoặc `POST /reload`), ghi log dự đoán ra Parquet, expose `/metrics` |
| Phát lại | `src/api/replay.py` | Giả lập lưu lượng production: gửi các lô của `production_sim` theo thời gian thật; ghi nhãn của lô *k* sau khi gửi lô *k*+1 |
| Giám sát | `src/monitoring/live.py`, `drift.py`, `push.py` | Cắt log thành lô 20k dòng; drift Evidently (ngưỡng từng cột đã hiệu chỉnh); ghép nhãn, tính recall/FPR; đẩy lên Pushgateway |
| Điều phối | `pipelines/airflow/dags/`, `src/pipelines/tasks.py` | Lịch giám sát, kích hoạt và các bước retrain; trạng thái dùng chung trong `logs/monitoring` |

---

## 2. Luồng vận hành theo thời gian

```mermaid
sequenceDiagram
    autonumber
    participant C as Client / replay.py
    participant A as FastAPI
    participant L as logs/
    participant M as Airflow: ids_monitoring
    participant G as Pushgateway → Grafana
    participant R as Airflow: ids_retrain
    participant F as MLflow Registry

    F->>A: nạp @champion (v1) và ngưỡng trong metadata
    loop mỗi lô lưu lượng
        C->>A: POST /predict/batch (70 đặc trưng, request_id, timestamp)
        A-->>C: score · Benign/Attack
        A->>L: logs/predictions (score, prediction, model_version)
        C->>L: logs/labels: nhãn của lô trước (đến trễ 1 lô)
    end
    loop mỗi 2 phút
        M->>L: đọc log và nhãn mới, cắt lô 20k dòng
        M->>M: drift (Evidently) + recall/FPR khi nhãn đến
        M->>G: ids_drift_share · ids_recall · ids_retrain_trigger…
        Note over G: drift / tỉ lệ cảnh báo cao → cảnh báo vàng (chỉ báo)<br/>recall giảm → cảnh báo đỏ
    end
    M->>R: kích hoạt khi recall một lớp < 0,5 (≥ 30 mẫu) và hết thời gian chờ
    R->>L: train.parquet + mọi dòng đã có nhãn trong log
    R->>F: đăng ký challenger (@challenger)
    R->>R: so sánh champion vs challenger trên test + holdout các ngày đã qua
    alt challenger đạt mọi tiêu chí
        R->>F: promote: @champion = challenger, champion cũ → @previous
        R->>A: POST /reload
        F->>A: nạp champion mới, Grafana đánh dấu đổi model
    else challenger không đạt
        R->>L: giữ champion, đặt lại bằng chứng (cần mẫu mới mới kích hoạt lại)
    end
    R->>G: ids_retrain_total · ids_promotion_total
```

**Ví dụ thực tế** (chạy trong Docker ngày 01/12, [AIRFLOW.md](AIRFLOW.md) mục 3):
1. Web Attack xuất hiện ngày 22/02; recall của v1 = 0,015 → kích hoạt.
2. Challenger v3 bị loại vì làm giảm recall Slowloris.
3. Sau 47 mẫu Web mới, hệ thống kích hoạt lại; v4 đạt → `@champion = v4` → API đổi model.

---

## 3. Quyết định tái huấn luyện

```mermaid
flowchart TD
    A["Nhãn của một lô đến"] --> B["Tính recall/FPR của lô;<br/>cộng dồn theo phiên bản champion<br/>(từ lần quyết định gần nhất)"]
    B --> C{"Recall một lớp tấn công < 0,5<br/>trên ≥ 30 mẫu?<br/>hoặc recall tổng thể giảm > 0,1<br/>so với test?"}
    C -->|không| D["Không retrain.<br/>Drift / tỉ lệ cảnh báo cao<br/>chỉ là cảnh báo vàng"]
    C -->|có| E{"Đang có lần retrain<br/>chưa xong?"}
    E -->|có| W["Chờ"]
    E -->|không| F{"Đã qua ≥ 5 lô<br/>kể từ lần quyết định trước?"}
    F -->|chưa| W
    F -->|rồi| G["ids_retrain: huấn luyện challenger<br/>train + dữ liệu đã có nhãn"]
    G --> H{"Champion–Challenger<br/>trên test + holdout các ngày đã qua"}
    H -->|"đạt mọi tiêu chí"| I["Promote @champion<br/>POST /reload<br/>số liệu cộng dồn mới cho bản mới"]
    H -->|"không đạt"| J["Giữ champion<br/>đặt lại bằng chứng<br/>đếm thất bại theo lớp"]
    G -. lỗi .-> K["record_failed: gỡ cờ,<br/>tính thời gian chờ"]
    H -. lỗi .-> K
```

**Tiêu chí Champion–Challenger** (`models.yaml`, mục `promotion`). Challenger phải đạt **tất cả** các tiêu chí sau:

| Tiêu chí | Ngưỡng |
|---|---|
| FPR | ≤ 0,01 và không tăng quá 0,002 so với champion |
| PR-AUC, Macro-F1 | không giảm quá 0,005 |
| Recall từng lớp tấn công đã biết (≥ 30 mẫu trên holdout) | không giảm quá 0,02 |
| Lớp mục tiêu (tấn công mới, không có trong train) | ít nhất một lớp tăng ≥ 0,01 |
| Thời gian suy luận | ≤ 2 lần champion |

**Vì sao drift không tự kích hoạt retrain:**
- Kịch bản 2 cho thấy Benign ở các ngày mới không drift vượt mức dao động tự nhiên.
- Ngược lại, tấn công mới (Bot, Infiltration) gần như **không làm data drift báo động**, vì mô hình chấm chúng giống Benign.
- Chỉ recall tính khi nhãn đến mới phát hiện được. Kết quả chi tiết nằm ở `reports/monitoring/`.

---

## 4. Hai chế độ chạy: thực nghiệm offline và vận hành

Cùng một logic (bộ phát hiện drift, điều kiện kích hoạt, `Retrainer`, Champion–Challenger) được dùng ở hai chế độ:

| | Thực nghiệm offline | Vận hành (Docker + Airflow) |
|---|---|---|
| Nguồn dữ liệu | Các lô của `production_sim` (`scenarios.py`) | Log dự đoán và nhãn của API |
| Giám sát | `python -m src.monitoring.drift --scenario s0/s1/s2` | DAG `ids_monitoring` (`live.py`) |
| Retrain | `python -m src.monitoring.simulate` (registry riêng `cic-ids-binary-sim`) | DAG `ids_retrain` (registry thật, API đổi model) |
| Mục đích | Số liệu cho báo cáo: 128 lô, nhiều lần retrain, không cần chạy API | Minh họa hệ thống chạy thật, end-to-end |
| Kết quả | `reports/monitoring/*.json, csv, png`, MLflow | Airflow UI, Grafana, MLflow, `logs/monitoring/rows.jsonl` |

**Kết quả chính của thực nghiệm offline** (champion v1, luồng s1):

| | Không retrain | Có retrain (16 lần, 4 lần promote) |
|---|---|---|
| Web Attack (688 mẫu) | 1,2% | **40,0%** (96–100% ở các lô cuối 23/02) |
| Infiltration (111.473) | 0,6% | 0,8%: retrain không cải thiện được, các challenger đều bị loại |
| Bot (115.628) | 0% | 0%: challenger bắt ~84% Bot nhưng bị loại vì làm giảm recall Web/Slowloris |
