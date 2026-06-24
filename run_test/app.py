import os
import re
from functools import wraps

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from auth_store import create_user, get_user_by_username, init_db, username_exists

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("APP_SECRET_KEY", "change-this-secret-in-production")

ADMIN_USERNAME = os.getenv("APP_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("APP_PASSWORD", "admin123")
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_]{3,32}$")
RESERVED_USERNAMES = {"admin", ADMIN_USERNAME.lower()}
_predictor = None

init_db()


def get_predictor():
    global _predictor
    if _predictor is None:
        from model_service import predictor as model_predictor

        _predictor = model_predictor
    return _predictor


def _set_login_session(username: str):
    session["logged_in"] = True
    session["username"] = username


def _json_payload():
    return request.get_json(silent=True) or {}


def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if not session.get("logged_in"):
            if request.path.startswith("/api/"):
                return jsonify({"ok": False, "message": "未登录或登录已过期"}), 401
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped_view


@app.get("/")
def index():
    if session.get("logged_in"):
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        if session.get("logged_in"):
            return redirect(url_for("dashboard"))
        return render_template("login.html")

    payload = _json_payload()
    username = (payload.get("username") or "").strip()
    password = payload.get("password") or ""

    if not username or not password:
        return jsonify({"ok": False, "message": "请输入用户名和密码"}), 400

    user = get_user_by_username(username)
    if user and int(user.get("is_active", 0)) == 1:
        if check_password_hash(user["password_hash"], password):
            _set_login_session(user["username"])
            return jsonify({"ok": True})

    if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
        _set_login_session(username)
        return jsonify({"ok": True})

    return jsonify({"ok": False, "message": "用户名或密码错误"}), 401


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        if session.get("logged_in"):
            return redirect(url_for("dashboard"))
        return render_template("register.html")

    payload = _json_payload()
    username = (payload.get("username") or "").strip()
    password = payload.get("password") or ""
    confirm_password = payload.get("confirm_password") or ""

    if not username or not password or not confirm_password:
        return jsonify({"ok": False, "message": "请完整填写注册信息"}), 400

    if not USERNAME_PATTERN.fullmatch(username):
        return (
            jsonify(
                {
                    "ok": False,
                    "message": "用户名需为 3-32 位，仅支持字母、数字、下划线",
                }
            ),
            400,
        )

    if username.lower() in RESERVED_USERNAMES:
        return jsonify({"ok": False, "message": "该用户名不可注册"}), 400

    if len(password) < 8:
        return jsonify({"ok": False, "message": "密码长度至少 8 位"}), 400

    if password != confirm_password:
        return jsonify({"ok": False, "message": "两次输入的密码不一致"}), 400

    if username_exists(username):
        return jsonify({"ok": False, "message": "用户名已存在"}), 409

    try:
        password_hash = generate_password_hash(password)
        user = create_user(username, password_hash)
    except Exception as exc:
        return jsonify({"ok": False, "message": f"注册失败：{exc}"}), 500

    if not user:
        return jsonify({"ok": False, "message": "用户名已存在"}), 409

    _set_login_session(user["username"])
    return jsonify({"ok": True})


@app.get("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", username=session.get("username", ADMIN_USERNAME))


@app.post("/logout")
@login_required
def logout():
    session.clear()
    return jsonify({"ok": True})


@app.post("/api/predict")
@login_required
def predict():
    payload = _json_payload()
    url = (payload.get("url") or "").strip()

    if not url:
        return jsonify({"ok": False, "message": "请输入需要检测的 URL"}), 400

    try:
        result = get_predictor().predict_url(url)
    except Exception as exc:
        return (
            jsonify(
                {
                    "ok": False,
                    "message": f"模型服务不可用：{exc}",
                }
            ),
            500,
        )
    return jsonify({"ok": True, "result": result})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
