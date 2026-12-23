"""
src/app.py
Máy chủ Flask RESTful Web Server phục vụ API chẩn đoán bệnh thận.
"""

import json
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from flask import Flask, jsonify, render_template, request

sys.dont_write_bytecode = True

# Đảm bảo thư mục gốc dự án luôn nằm trong PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from src.config import ALL_FEATURES, MODEL_PIPELINE_PATH
    from src.data_loader import CKDDataLoader
    from src.model_logic import CKDPredictor
except ModuleNotFoundError:
    from config import ALL_FEATURES, MODEL_PIPELINE_PATH
    from data_loader import CKDDataLoader
    from model_logic import CKDPredictor

app = Flask(
    __name__,
    template_folder=str(ROOT_DIR / "templates"),
    static_folder=str(ROOT_DIR / "static"),
)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["PATIENT_DB_PATH"] = str(ROOT_DIR / "data" / "patients.db")

predictor = CKDPredictor()

# Bộ đệm dữ liệu 400 ca bệnh án gốc
_dataset_cache = None


@contextmanager
def patient_db_connection():
    """Open a short-lived connection to the patient registry database."""
    db_path = Path(app.config["PATIENT_DB_PATH"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()


def normalize_patient(data):
    """Validate and normalize a patient record received from the API."""
    if not isinstance(data, dict):
        raise ValueError("Thông tin bệnh nhân phải là JSON object.")

    mrn = str(data.get("mrn", "")).strip()
    name = str(data.get("name", "")).strip()
    if not mrn or not name:
        raise ValueError("Mã hồ sơ và họ tên bệnh nhân là bắt buộc.")
    if len(mrn) > 50 or "/" in mrn or "\\" in mrn:
        raise ValueError("Mã hồ sơ tối đa 50 ký tự và không được chứa dấu gạch chéo.")

    age_value = data.get("age")
    if isinstance(age_value, bool) or (
        isinstance(age_value, float) and not age_value.is_integer()
    ):
        raise ValueError("Tuổi bệnh nhân phải là số nguyên từ 1 đến 120.")
    try:
        age = int(age_value)
    except (TypeError, ValueError):
        raise ValueError("Tuổi bệnh nhân phải là số nguyên từ 1 đến 120.") from None
    if not 1 <= age <= 120:
        raise ValueError("Tuổi bệnh nhân phải nằm trong khoảng 1 đến 120.")

    gender = str(data.get("gender", "")).strip().lower()
    if gender not in {"male", "female"}:
        raise ValueError("Giới tính không hợp lệ.")

    status = str(data.get("status", "waiting")).strip().lower()
    if status not in {"waiting", "critical", "analyzed"}:
        raise ValueError("Trạng thái bệnh nhân không hợp lệ.")

    admission_status = str(data.get("admissionStatus", "admitted_waiting")).strip().lower()
    if admission_status not in {
        "admitted_waiting",
        "in_exam",
        "examined",
        "follow_up",
        "discharged",
    }:
        raise ValueError("Tình trạng tiếp nhận bệnh nhân không hợp lệ.")

    lab_data = data.get("labData", {})
    if not isinstance(lab_data, dict):
        raise ValueError("Dữ liệu xét nghiệm phải là JSON object.")

    status_labels = {
        "waiting": "⏳ Chờ Hội Chẩn",
        "critical": "⚠️ Nguy cơ cao",
        "analyzed": "✓ Đã phân tích",
    }

    return {
        "mrn": mrn,
        "name": name,
        "age": age,
        "gender": gender,
        "bhyt": str(data.get("bhyt", "")).strip(),
        "bed": str(data.get("bed", "")).strip(),
        "contact": str(data.get("contact", "")).strip(),
        "doctor": str(data.get("doctor", "")).strip(),
        "symptoms": str(data.get("symptoms", "")).strip(),
        "status": status,
        "statusText": str(data.get("statusText") or status_labels[status]).strip(),
        "admissionStatus": admission_status,
        "egfrEst": str(data.get("egfrEst", "Chưa xét nghiệm")).strip(),
        "labData": lab_data,
    }


def initialize_patient_store():
    """Create the patient store and import its initial sample records once."""
    with patient_db_connection() as connection:
        with connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS patients ("
                "mrn TEXT PRIMARY KEY, data TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS patient_store_meta ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            seeded = connection.execute(
                "SELECT value FROM patient_store_meta WHERE key = 'seeded'"
            ).fetchone()
            if seeded is None:
                seed_path = ROOT_DIR / "data" / "patients_seed.json"
                seed_records = json.loads(seed_path.read_text(encoding="utf-8"))
                patients = [normalize_patient(record) for record in seed_records]
                connection.executemany(
                    "INSERT INTO patients (mrn, data) VALUES (?, ?)",
                    [(patient["mrn"], json.dumps(patient, ensure_ascii=False)) for patient in patients],
                )
                connection.execute(
                    "INSERT INTO patient_store_meta (key, value) VALUES ('seeded', 'true')"
                )


initialize_patient_store()


def get_cached_dataset():
    global _dataset_cache
    if _dataset_cache is None:
        loader = CKDDataLoader()
        _dataset_cache = loader.get_raw_dataset_for_table()
    return _dataset_cache


@app.route("/api/patients", methods=["GET"])
def get_patients():
    """Return the persisted patient intake list."""
    initialize_patient_store()
    with patient_db_connection() as connection:
        rows = connection.execute(
            "SELECT data FROM patients ORDER BY rowid"
        ).fetchall()
    records = [json.loads(row["data"]) for row in rows]
    for record in records:
        record.setdefault("admissionStatus", "admitted_waiting")
    return jsonify({
        "status": "success",
        "records": records,
    })


@app.route("/api/patients", methods=["POST"])
def create_patient():
    """Add a patient to the intake list."""
    try:
        patient = normalize_patient(request.get_json(silent=True))
    except ValueError as error:
        return jsonify({"status": "error", "message": str(error)}), 400

    initialize_patient_store()
    try:
        with patient_db_connection() as connection:
            with connection:
                connection.execute(
                    "INSERT INTO patients (mrn, data) VALUES (?, ?)",
                    (patient["mrn"], json.dumps(patient, ensure_ascii=False)),
                )
    except sqlite3.IntegrityError:
        return jsonify({
            "status": "error",
            "message": "Mã hồ sơ bệnh nhân đã tồn tại.",
        }), 409

    return jsonify({"status": "success", "data": patient}), 201


@app.route("/api/patients/<mrn>", methods=["PUT"])
def update_patient(mrn):
    """Update an existing patient while preserving the record key."""
    data = request.get_json(silent=True)
    if isinstance(data, dict) and data.get("mrn", mrn) != mrn:
        return jsonify({
            "status": "error",
            "message": "Không thể thay đổi mã hồ sơ khi cập nhật.",
        }), 400
    if isinstance(data, dict):
        data = {**data, "mrn": mrn}
    try:
        patient = normalize_patient(data)
    except ValueError as error:
        return jsonify({"status": "error", "message": str(error)}), 400

    initialize_patient_store()
    with patient_db_connection() as connection:
        with connection:
            cursor = connection.execute(
                "UPDATE patients SET data = ? WHERE mrn = ?",
                (json.dumps(patient, ensure_ascii=False), mrn),
            )
    if cursor.rowcount == 0:
        return jsonify({
            "status": "error",
            "message": "Không tìm thấy bệnh nhân cần cập nhật.",
        }), 404
    return jsonify({"status": "success", "data": patient})


@app.route("/api/patients/<mrn>", methods=["DELETE"])
def delete_patient(mrn):
    """Remove a patient from the intake list."""
    initialize_patient_store()
    with patient_db_connection() as connection:
        with connection:
            cursor = connection.execute("DELETE FROM patients WHERE mrn = ?", (mrn,))
    if cursor.rowcount == 0:
        return jsonify({
            "status": "error",
            "message": "Không tìm thấy bệnh nhân cần xóa.",
        }), 404
    return jsonify({"status": "success"})


# Khởi tạo mô hình khi server bật
try:
    predictor.load_model()
    print("[INFO] Đã nạp mô hình từ đĩa cứng thành công.")
except Exception:
    print("[WARN] Chưa có mô hình đã lưu! Tiến hành huấn luyện tự động từ file dữ liệu gốc...")
    loader = CKDDataLoader()
    df_clean = loader.load_and_clean_raw_data()
    X_train, X_test, y_train, y_test = loader.split_data(df_clean)
    predictor.train_and_save(X_train, y_train)


@app.route("/")
def index():
    """Hiển thị giao diện Web chính của bác sĩ."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    """Endpoint kiểm tra trạng thái hoạt động của hệ thống."""
    return jsonify({
        "status": "healthy",
        "service": "Kidney Disease Diagnosis API (BT04)",
        "model_loaded": predictor.pipeline is not None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


@app.route("/api/benchmarks", methods=["GET"])
def get_benchmarks():
    """Endpoint trả về bảng giá trị khoảng chuẩn sinh lý người bình thường."""
    try:
        from src.config import CLINICAL_BENCHMARKS
    except ModuleNotFoundError:
        from config import CLINICAL_BENCHMARKS

    return jsonify({
        "status": "success",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": CLINICAL_BENCHMARKS,
    })


@app.route("/api/dataset", methods=["GET"])
def get_dataset():
    """
    Endpoint trả về toàn bộ dữ liệu 400 ca bệnh án phục vụ Dataset Explorer.
    Hỗ trợ tìm kiếm, lọc theo nhãn phân loại (CKD / NotCKD) và phân trang mượt mà.
    """
    try:
        data = get_cached_dataset()
        records = data["records"]

        # 1. Lọc theo nhãn chẩn đoán thực tế
        filter_class = request.args.get("classification", "all").strip().lower()
        if filter_class in ["ckd", "notckd"]:
            filtered_records = [
                r for r in records if str(r.get("classification", "")).strip().lower() == filter_class
            ]
        else:
            filtered_records = records

        # 2. Tìm kiếm theo từ khóa (ID, tuổi, huyết áp, creatinine...)
        query = request.args.get("search", "").strip().lower()
        if query:
            filtered_records = [
                r for r in filtered_records
                if query in str(r.get("id", "")).lower()
                or query in str(r.get("age", "")).lower()
                or query in str(r.get("classification", "")).lower()
                or query in str(r.get("bp", "")).lower()
                or query in str(r.get("sc", "")).lower()
            ]

        # 3. Phân trang
        page = int(request.args.get("page", 1))
        page_size_param = request.args.get("page_size", "15").strip().lower()
        if page_size_param in ["all", "-1"]:
            page_size = len(filtered_records) if filtered_records else 15
            page = 1
        else:
            page_size = max(1, int(page_size_param))

        total_filtered = len(filtered_records)
        total_pages = max(1, (total_filtered + page_size - 1) // page_size) if page_size else 1
        page = min(max(1, page), total_pages)

        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        paged_records = filtered_records[start_idx:end_idx]

        return jsonify({
            "status": "success",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "total_count": data["total_count"],
                "ckd_count": data["ckd_count"],
                "notckd_count": data["notckd_count"],
                "ckd_pct": data["ckd_pct"],
                "notckd_pct": data["notckd_pct"],
            },
            "pagination": {
                "current_page": page,
                "page_size": page_size,
                "total_records": total_filtered,
                "total_pages": total_pages,
            },
            "records": paged_records,
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Lỗi nạp dữ liệu: {str(e)}"
        }), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Endpoint tiếp nhận dữ liệu bệnh nhân và trả về chẩn đoán kèm XAI.
    """
    try:
        data = request.get_json(force=True)
        if not data or not isinstance(data, dict):
            return jsonify({
                "status": "error",
                "message": "Payload không hợp lệ! Vui lòng truyền JSON object chứa các thuộc tính lâm sàng."
            }), 400

        result = predictor.predict_single_patient(data)
        return jsonify({
            "status": "success",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": result,
        }), 200

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Lỗi hệ thống khi dự báo: {str(e)}"
        }), 500


if __name__ == "__main__":
    print("[HUIT HOSPITAL] Khởi động máy chủ Web tại http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
