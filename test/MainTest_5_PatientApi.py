"""Tests for patient intake registry CRUD endpoints."""

import tempfile
import unittest
from pathlib import Path

from src.app import app, initialize_patient_store


class PatientApiTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = app.config["PATIENT_DB_PATH"]
        self.original_testing = app.config.get("TESTING", False)
        app.config["PATIENT_DB_PATH"] = str(Path(self.temp_dir.name) / "patients.db")
        app.config["TESTING"] = True
        initialize_patient_store()
        self.client = app.test_client()

    def tearDown(self):
        app.config["PATIENT_DB_PATH"] = self.original_db_path
        app.config["TESTING"] = self.original_testing
        self.temp_dir.cleanup()

    @staticmethod
    def patient_payload():
        return {
            "mrn": "BN-TEST-0001",
            "name": "Nguyễn Thị An",
            "age": 45,
            "gender": "female",
            "bhyt": "BHYT-TEST",
            "bed": "Phòng 101",
            "contact": "Tân Phú",
            "doctor": "BS. Kiểm thử",
            "symptoms": "Mệt mỏi",
            "status": "waiting",
            "egfrEst": "Chưa xét nghiệm",
            "labData": {"age": 45, "sc": 1.1},
        }

    def test_create_update_and_delete_patient(self):
        created = self.client.post("/api/patients", json=self.patient_payload())
        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.get_json()["data"]["mrn"], "BN-TEST-0001")
        self.assertEqual(
            created.get_json()["data"]["admissionStatus"],
            "admitted_waiting",
        )

        updated = self.client.put(
            "/api/patients/BN-TEST-0001",
            json={
                **self.patient_payload(),
                "name": "Nguyễn Thị Bình",
                "labData": {"age": 45, "sc": 2.5},
                "admissionStatus": "discharged",
            },
        )
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.get_json()["data"]["name"], "Nguyễn Thị Bình")
        self.assertEqual(updated.get_json()["data"]["labData"]["sc"], 2.5)
        self.assertEqual(updated.get_json()["data"]["admissionStatus"], "discharged")

        listed = self.client.get("/api/patients")
        records = listed.get_json()["records"]
        self.assertEqual(
            next(record for record in records if record["mrn"] == "BN-TEST-0001")["name"],
            "Nguyễn Thị Bình",
        )

        deleted = self.client.delete("/api/patients/BN-TEST-0001")
        self.assertEqual(deleted.status_code, 200)
        missing = self.client.delete("/api/patients/BN-TEST-0001")
        self.assertEqual(missing.status_code, 404)

    def test_rejects_duplicate_mrn_and_invalid_age(self):
        payload = self.patient_payload()
        self.assertEqual(self.client.post("/api/patients", json=payload).status_code, 201)
        duplicate = self.client.post("/api/patients", json=payload)
        self.assertEqual(duplicate.status_code, 409)

        invalid_age = self.client.post(
            "/api/patients",
            json={**payload, "mrn": "BN-TEST-0002", "age": 150},
        )
        self.assertEqual(invalid_age.status_code, 400)
        fractional_age = self.client.post(
            "/api/patients",
            json={**payload, "mrn": "BN-TEST-0003", "age": 45.5},
        )
        self.assertEqual(fractional_age.status_code, 400)

    def test_accepts_and_persists_admission_statuses(self):
        statuses = [
            "admitted_waiting",
            "in_exam",
            "examined",
            "follow_up",
            "discharged",
        ]
        for index, status in enumerate(statuses):
            payload = {
                **self.patient_payload(),
                "mrn": f"BN-STATUS-{index}",
                "admissionStatus": status,
            }
            created = self.client.post("/api/patients", json=payload)
            self.assertEqual(created.status_code, 201)
            self.assertEqual(created.get_json()["data"]["admissionStatus"], status)

        invalid = self.client.post(
            "/api/patients",
            json={
                **self.patient_payload(),
                "mrn": "BN-STATUS-INVALID",
                "admissionStatus": "unknown",
            },
        )
        self.assertEqual(invalid.status_code, 400)

    def test_dashboard_renders_patient_controls(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="btnAddPatient"', response.data)
        self.assertIn(b'id="patientEditorDialog"', response.data)
        for label in (
            "Đã nhập viện, chờ khám",
            "Đang khám",
            "Đã khám",
            "Tái khám",
            "Đã xuất viện",
        ):
            self.assertIn(label.encode("utf-8"), response.data)

    def test_patient_list_starts_with_seed_records(self):
        response = self.client.get("/api/patients")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.get_json()["records"]), 5)


if __name__ == "__main__":
    unittest.main()
