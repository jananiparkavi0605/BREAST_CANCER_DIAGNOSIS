import io, hashlib
import pytest
import numpy as np
import cv2
from app import app, db, User, Record, hash_pw


def make_png():
    img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def register(client, username="testuser", password="Test@1234",
             password2=None, phone="9876543210"):
    return client.post("/register", data={
        "username": username, "password": password,
        "password2": password2 or password, "phone": phone,
    }, follow_redirects=True)


def login(client, username="testuser", password="Test@1234"):
    return client.post("/login", data={
        "username": username, "password": password,
    }, follow_redirects=True)


@pytest.fixture(scope="function")
def client():
    app.config.update({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "SECRET_KEY": "test_secret",
    })
    with app.app_context():
        db.create_all()
        db.session.add(User(username="admin",
                            password=hash_pw("admin123"), role="admin"))
        db.session.commit()
    with app.test_client() as c:
        yield c
    with app.app_context():
        db.drop_all()


# ── 1. Registration ───────────────────────────────────────────────────────────
class TestRegistration:
    def test_valid(self, client):
        rv = register(client, username="u1")
        assert rv.status_code == 200
        assert b"All fields are required" not in rv.data

    def test_empty_username(self, client):
        rv = register(client, username="")
        assert b"All fields are required" in rv.data

    def test_empty_password(self, client):
        rv = client.post("/register", data={
            "username": "u2", "password": "", "password2": "", "phone": ""
        }, follow_redirects=True)
        assert b"All fields are required" in rv.data

    def test_password_mismatch(self, client):
        rv = register(client, password="abc12345", password2="xyz99999")
        assert b"Passwords do not match" in rv.data

    def test_duplicate_username(self, client):
        register(client, username="dup")
        rv = register(client, username="dup")
        assert b"Username already taken" in rv.data

    def test_sql_injection_safe(self, client):
        rv = register(client, username="' OR 1=1--")
        assert rv.status_code == 200

    def test_phone_optional(self, client):
        rv = register(client, username="nophone", phone="")
        assert b"All fields are required" not in rv.data


# ── 2. Login ──────────────────────────────────────────────────────────────────
class TestLogin:
    def test_valid_login(self, client):
        register(client, username="lu1")
        rv = login(client, username="lu1")
        assert b"Invalid" not in rv.data

    def test_wrong_password(self, client):
        register(client, username="lu2")
        rv = login(client, username="lu2", password="wrongpass")
        assert b"Invalid username or password" in rv.data

    def test_nonexistent_user(self, client):
        rv = login(client, username="ghost_xyz")
        assert b"Invalid username or password" in rv.data

    def test_empty_username(self, client):
        rv = client.post("/login", data={"username": "", "password": "pass"},
                         follow_redirects=True)
        assert b"Invalid username or password" in rv.data

    def test_empty_password(self, client):
        register(client, username="lu3")
        rv = client.post("/login", data={"username": "lu3", "password": ""},
                         follow_redirects=True)
        assert b"Invalid username or password" in rv.data

    def test_admin_redirects_to_admin_panel(self, client):
        rv = client.post("/login", data={"username": "admin", "password": "admin123"},
                         follow_redirects=False)
        assert rv.status_code == 302
        assert "/admin" in rv.headers["Location"]

    def test_sql_injection_safe(self, client):
        rv = client.post("/login", data={
            "username": "' OR '1'='1", "password": "x"
        }, follow_redirects=True)
        assert b"Invalid username or password" in rv.data

    def test_logout_clears_session(self, client):
        register(client, username="lu4")
        login(client, username="lu4")
        client.get("/logout", follow_redirects=True)
        rv = client.get("/", follow_redirects=False)
        assert rv.status_code == 302
        assert "/login" in rv.headers["Location"]


# ── 3. Protected Routes ───────────────────────────────────────────────────────
class TestProtectedRoutes:
    def _redir(self, rv):
        assert rv.status_code == 302
        assert "/login" in rv.headers["Location"]

    def test_index(self, client):
        self._redir(client.get("/", follow_redirects=False))

    def test_dashboard(self, client):
        self._redir(client.get("/dashboard", follow_redirects=False))

    def test_history(self, client):
        self._redir(client.get("/history", follow_redirects=False))

    def test_performance(self, client):
        self._redir(client.get("/performance", follow_redirects=False))

    def test_profile(self, client):
        self._redir(client.get("/profile", follow_redirects=False))

    def test_export(self, client):
        self._redir(client.get("/history/export", follow_redirects=False))

    def test_admin_blocks_regular_user(self, client):
        register(client, username="reg1")
        login(client, username="reg1")
        rv = client.get("/admin", follow_redirects=False)
        assert rv.status_code == 302

    def test_admin_accessible_by_admin(self, client):
        client.post("/login", data={"username": "admin", "password": "admin123"},
                    follow_redirects=True)
        assert client.get("/admin").status_code == 200


# ── 4. Predict Endpoint ───────────────────────────────────────────────────────
class TestPredict:
    def test_requires_login(self, client):
        rv = client.post("/predict", data={})
        assert rv.status_code == 401
        assert b"Not logged in" in rv.data

    def test_missing_name(self, client):
        register(client, username="pr1")
        login(client, username="pr1")
        rv = client.post("/predict", data={
            "name": "", "age": "30", "modality": "Ultrasound",
            "image": (io.BytesIO(make_png()), "t.png"),
        }, content_type="multipart/form-data")
        assert rv.status_code == 400
        assert b"name is required" in rv.data

    def test_invalid_modality(self, client):
        register(client, username="pr2")
        login(client, username="pr2")
        rv = client.post("/predict", data={
            "name": "P", "age": "30", "modality": "X-Ray",
            "image": (io.BytesIO(make_png()), "t.png"),
        }, content_type="multipart/form-data")
        assert rv.status_code == 400
        assert b"Invalid modality" in rv.data

    def test_missing_image(self, client):
        register(client, username="pr3")
        login(client, username="pr3")
        rv = client.post("/predict", data={
            "name": "P", "age": "30", "modality": "Ultrasound",
        })
        assert rv.status_code == 400
        assert b"image is required" in rv.data

    def test_non_image_file(self, client):
        register(client, username="pr4")
        login(client, username="pr4")
        rv = client.post("/predict", data={
            "name": "P", "age": "30", "modality": "Ultrasound",
            "image": (io.BytesIO(b"not an image"), "f.txt"),
        }, content_type="multipart/form-data")
        assert rv.status_code in (400, 500)

    def test_corrupted_image(self, client):
        register(client, username="pr5")
        login(client, username="pr5")
        rv = client.post("/predict", data={
            "name": "P", "age": "30", "modality": "Ultrasound",
            "image": (io.BytesIO(b"\x00\x01\x02corrupted"), "bad.png"),
        }, content_type="multipart/form-data")
        assert rv.status_code in (400, 500)


# ── 5. Profile Update ─────────────────────────────────────────────────────────
class TestProfile:
    def test_empty_username(self, client):
        register(client, username="pf1")
        login(client, username="pf1")
        rv = client.post("/profile", data={
            "username": "", "phone": "", "password": "", "password2": ""
        }, follow_redirects=True)
        assert b"Username cannot be empty" in rv.data

    def test_duplicate_username(self, client):
        register(client, username="pf2")
        register(client, username="pf3")
        login(client, username="pf2")
        rv = client.post("/profile", data={
            "username": "pf3", "phone": "", "password": "", "password2": ""
        }, follow_redirects=True)
        assert b"Username already taken" in rv.data

    def test_password_mismatch(self, client):
        register(client, username="pf4")
        login(client, username="pf4")
        rv = client.post("/profile", data={
            "username": "pf4", "phone": "",
            "password": "new1", "password2": "new2"
        }, follow_redirects=True)
        assert b"Passwords do not match" in rv.data

    def test_valid_update(self, client):
        register(client, username="pf5")
        login(client, username="pf5")
        rv = client.post("/profile", data={
            "username": "pf5_new", "phone": "9999999999",
            "password": "", "password2": ""
        }, follow_redirects=True)
        assert b"Profile updated successfully" in rv.data

    def test_blank_password_keeps_old(self, client):
        register(client, username="pf6", password="OldPass@1")
        login(client, username="pf6", password="OldPass@1")
        client.post("/profile", data={
            "username": "pf6", "phone": "", "password": "", "password2": ""
        }, follow_redirects=True)
        client.get("/logout")
        rv = login(client, username="pf6", password="OldPass@1")
        assert b"Invalid" not in rv.data


# ── 6. PDF Report ─────────────────────────────────────────────────────────────
class TestPDFReport:
    def test_requires_login(self, client):
        rv = client.get("/report/pdf/fakeuid", follow_redirects=False)
        assert rv.status_code == 302

    def test_fake_uid_404(self, client):
        register(client, username="pdf1")
        login(client, username="pdf1")
        assert client.get("/report/pdf/doesnotexist").status_code == 404

    def test_other_users_record_404(self, client):
        register(client, username="ua")
        register(client, username="ub")
        with app.app_context():
            ub = User.query.filter_by(username="ub").first()
            db.session.add(Record(
                user_id=ub.id, uid="uid_ub_001",
                name="B Patient", age="40", modality="Ultrasound",
                prediction="Benign", prob=10.0, accuracy=95.0,
                gradcam="fake", shap_img=None, orig_img=None
            ))
            db.session.commit()
        login(client, username="ua")
        assert client.get("/report/pdf/uid_ub_001").status_code == 404


# ── 7. History ────────────────────────────────────────────────────────────────
class TestHistory:
    def test_page_loads(self, client):
        register(client, username="h1")
        login(client, username="h1")
        assert client.get("/history").status_code == 200

    def test_export_has_csv_header(self, client):
        register(client, username="h2")
        login(client, username="h2")
        rv = client.get("/history/export")
        assert rv.status_code == 200
        assert b"Patient Name" in rv.data

    def test_clear_removes_records(self, client):
        register(client, username="h3")
        login(client, username="h3")
        with app.app_context():
            u = User.query.filter_by(username="h3").first()
            db.session.add(Record(
                user_id=u.id, name="T", age="25",
                modality="Ultrasound", prediction="Benign",
                prob=5.0, accuracy=95.0,
                gradcam="fake", shap_img=None, orig_img=None
            ))
            db.session.commit()
        client.post("/history/clear", follow_redirects=True)
        with app.app_context():
            u = User.query.filter_by(username="h3").first()
            assert Record.query.filter_by(user_id=u.id).count() == 0


# ── 8. Admin ──────────────────────────────────────────────────────────────────
class TestAdmin:
    def test_cannot_delete_self(self, client):
        client.post("/login", data={"username": "admin", "password": "admin123"},
                    follow_redirects=True)
        with app.app_context():
            aid = User.query.filter_by(username="admin").first().id
        client.post(f"/admin/delete_user/{aid}", follow_redirects=True)
        with app.app_context():
            assert User.query.filter_by(username="admin").first() is not None

    def test_can_delete_regular_user(self, client):
        register(client, username="del1")
        client.get("/logout")
        client.post("/login", data={"username": "admin", "password": "admin123"},
                    follow_redirects=True)
        with app.app_context():
            uid = User.query.filter_by(username="del1").first().id
        client.post(f"/admin/delete_user/{uid}", follow_redirects=True)
        with app.app_context():
            assert User.query.filter_by(username="del1").first() is None

    def test_regular_user_blocked(self, client):
        register(client, username="notadmin")
        login(client, username="notadmin")
        rv = client.get("/admin", follow_redirects=False)
        assert rv.status_code == 302


# ── 9. Error Handlers ─────────────────────────────────────────────────────────
class TestErrorHandlers:
    def test_404(self, client):
        assert client.get("/this/does/not/exist").status_code == 404
