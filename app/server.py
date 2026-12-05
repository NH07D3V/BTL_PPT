"""Chạy thư viện bài toán trên 127.0.0.1 bằng python -m app.server."""

from __future__ import annotations

import argparse
import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit
import webbrowser

from app.runners import RUNNERS
from app.vault import load_vault

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ROOT / "chapters"
SIMULATIONS = Path(__file__).with_name("simulations")
STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": (STATIC / "index.html", "text/html; charset=utf-8"),
    "/library.css": (STATIC / "library.css", "text/css; charset=utf-8"),
    "/static-solvers.js": (STATIC / "static-solvers.js", "text/javascript; charset=utf-8"),
    "/library.js": (STATIC / "library.js", "text/javascript; charset=utf-8"),
    "/threeui/threeui.css": (STATIC / "threeui" / "threeui.css", "text/css; charset=utf-8"),
    "/threeui/constellation-field.js": (
        STATIC / "threeui" / "constellation-field.js",
        "text/javascript; charset=utf-8",
    ),
    "/threeui/sources/interface-lines.html": (
        STATIC / "threeui" / "sources" / "interface-lines.html",
        "text/html; charset=utf-8",
    ),
}
MAX_INPUT_BYTES = 2048


class InvalidInput(ValueError):
    """Yêu cầu chạy bài không hợp lệ."""


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def load_catalog() -> list[dict]:
    """Đọc danh sách bài từ các thư mục lessons của từng chương."""
    chapters = load_json(Path(__file__).with_name("chapters.json"))
    for chapter in chapters:
        chapter["lessons"] = []
        for manifest in sorted((CHAPTERS / chapter["id"] / "lessons").glob("*/lesson.json")):
            lesson = load_json(manifest)
            chapter["lessons"].append({
                "id": f"{chapter['id']}/{manifest.parent.name}",
                "title": lesson["title"],
                "summary": lesson["summary"],
                "kind": lesson["kind"],
            })
    return chapters


def find_lesson(lesson_id: str) -> tuple[dict, dict, Path]:
    for chapter in load_catalog():
        for entry in chapter["lessons"]:
            if entry["id"] == lesson_id:
                directory = CHAPTERS / lesson_id.split("/")[0] / "lessons" / lesson_id.split("/")[1]
                return chapter, load_json(directory / "lesson.json"), directory
    raise KeyError(lesson_id)


def load_simulations() -> list[dict]:
    entries = []
    for path in SIMULATIONS.glob("*/simulation.json"):
        manifest = load_json(path)
        entries.append({
            "id": path.parent.name, "title": manifest["title"], "summary": manifest["summary"],
            "chapter": manifest["chapter"], "aliases": manifest.get("aliases", []),
            "order": manifest["order"],
        })
    return sorted(entries, key=lambda entry: entry["order"])


def find_simulation(simulation_id: str) -> tuple[dict, Path]:
    if not any(entry["id"] == simulation_id for entry in load_simulations()):
        raise KeyError(simulation_id)
    directory = SIMULATIONS / simulation_id
    manifest = load_json(directory / "simulation.json")
    if related := manifest.get("related"):
        _, lesson, _ = find_lesson(related)
        manifest = {**lesson, **manifest}
    return manifest, directory


def read_source(reference: dict) -> dict:
    """Tìm hàm theo tên để mã hiển thị tự cập nhật khi số dòng thay đổi."""
    file = (ROOT / reference["file"]).resolve()
    roots = (
        ROOT / "src" / "mlmath",
        CHAPTERS,
        ROOT / "tests",
        ROOT / "integration",
        ROOT / "app" / "runners.py",
    )
    if file.suffix != ".py" or not any(file.is_relative_to(base) for base in roots):
        raise ValueError(f"Đường dẫn mã nguồn không hợp lệ {reference['file']}")
    text = file.read_text(encoding="utf-8-sig")
    for node in ast.parse(text, filename=str(file)).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == reference["symbol"]:
            start = min([node.lineno, *(item.lineno for item in node.decorator_list)])
            return {
                **reference,
                "line": start,
                "code": "".join(text.splitlines(keepends=True)[start - 1:node.end_lineno]),
            }
    raise ValueError(f"Không tìm thấy hàm {reference['symbol']} trong {reference['file']}")


def read_run_inputs(fields: list[dict], submitted: object) -> dict:
    if not isinstance(submitted, dict):
        raise InvalidInput("Đầu vào phải là một đối tượng JSON.")
    if submitted.keys() - {field["id"] for field in fields}:
        raise InvalidInput("Có thông số đầu vào không được bài này hỗ trợ.")
    values = {}
    for field in fields:
        key = field["id"]
        value = submitted.get(key, field["default"])
        if field["type"] == "select":
            if value not in [option["value"] for option in field["options"]]:
                raise InvalidInput(f'{field["label"]} không hợp lệ.')
        else:
            numeric = type(value) is int or (type(value) is float and math.isfinite(value))
            integer_only = field["type"] in {"integer", "log-range", "count-batch"}
            if integer_only:
                numeric = type(value) is int
            if not numeric or not field["min"] <= value <= field["max"]:
                unit = "số nguyên" if integer_only else "số"
                raise InvalidInput(f'{field["label"]} phải là {unit} từ {field["min"]} đến {field["max"]}.')
        values[key] = value
    return values


class LibraryHandler(BaseHTTPRequestHandler):
    def send_data(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://code.iconify.design https://cdnjs.cloudflare.com; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: https://hoirqrkdgbmvpwutwuwj.supabase.co; "
            "connect-src 'self' https://api.iconify.design; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'self'",
        )
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # Trình duyệt có thể hủy lần chạy khi chuyển bài hoặc đổi đầu vào.
            pass

    def send_json(self, data: dict | list, status: int = 200) -> None:
        self.send_data(
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status,
        )

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        if path in ASSETS:
            file, content_type = ASSETS[path]
            self.send_data(file.read_bytes(), content_type)
        elif path == "/api/catalog":
            self.serve_api(load_catalog)
        elif path == "/api/simulations":
            self.serve_api(load_simulations)
        elif path == "/api/vault":
            self.serve_api(load_vault)
        elif path == "/api/source":
            query = parse_qs(parsed.query)
            file = (query.get("file") or [""])[0].strip()
            symbol = (query.get("symbol") or [""])[0].strip()
            self.serve_api(lambda: self.source_snippet(file, symbol))
        elif path.startswith("/api/simulations/"):
            self.serve_api(lambda: self.simulation_detail(path.removeprefix("/api/simulations/")))
        elif path.startswith("/api/lessons/"):
            self.serve_api(lambda: self.lesson_detail(path.removeprefix("/api/lessons/")))
        else:
            self.send_json({"error": "Không tìm thấy trang này."}, 404)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path.startswith("/api/lessons/") and path.endswith("/run"):
            lesson_id = path.removeprefix("/api/lessons/").removesuffix("/run")
            self.serve_api(lambda: self.run_lesson(lesson_id))
        elif path.startswith("/api/simulations/") and path.endswith("/run"):
            simulation_id = path.removeprefix("/api/simulations/").removesuffix("/run")
            self.serve_api(lambda: self.run_exercise(find_simulation(simulation_id)[0]))
        else:
            self.send_json({"error": "Không tìm thấy thao tác này."}, 404)

    def source_snippet(self, file: str, symbol: str) -> dict:
        if not file or not symbol:
            raise InvalidInput("Thiếu tham số file hoặc symbol.")
        try:
            return read_source({"file": file, "symbol": symbol})
        except ValueError as error:
            raise KeyError(str(error)) from error

    def lesson_detail(self, lesson_id: str) -> dict:
        chapter, lesson, directory = find_lesson(lesson_id)
        return {
            "id": lesson_id,
            "chapter": chapter["title"],
            "title": lesson["title"],
            "kind": lesson["kind"],
            "problem": (directory / "problem.md").read_text(encoding="utf-8"),
            "solution": (directory / "solution.md").read_text(encoding="utf-8"),
            "sources": [read_source(reference) for reference in lesson["sources"]],
            "inputs": lesson.get("inputs", []),
        }

    def simulation_detail(self, simulation_id: str) -> dict:
        manifest, directory = find_simulation(simulation_id)
        content = {}
        for section in ("problem", "solution"):
            path = directory / f"{section}.md"
            if path.is_file():
                content[section] = path.read_text(encoding="utf-8")
        return {
            **manifest,
            **content,
            "id": simulation_id,
            "sources": [read_source(reference) for reference in manifest["sources"]],
        }

    def run_lesson(self, lesson_id: str) -> dict:
        _, lesson, _ = find_lesson(lesson_id)
        return self.run_exercise(lesson)

    def run_exercise(self, exercise: dict) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= MAX_INPUT_BYTES:
                raise InvalidInput("Kích thước đầu vào không hợp lệ.")
            submitted = json.loads(self.rfile.read(length)) if length else {}
        except InvalidInput:
            raise
        except ValueError as error:
            raise InvalidInput("Đầu vào phải là JSON hợp lệ.") from error
        inputs = read_run_inputs(exercise.get("inputs", []), submitted)
        return {**RUNNERS[exercise["runner"]](**inputs), "inputs": inputs}

    def serve_api(self, action) -> None:
        try:
            self.send_json(action())
        except InvalidInput as error:
            self.send_json({"error": str(error)}, 400)
        except KeyError as error:
            self.log_error("Bài hoặc hàm giải không có: %s", error)
            self.send_json({"error": "Không tìm thấy bài toán hoặc hàm giải."}, 404)
        except (ArithmeticError, ImportError, OSError, RuntimeError, ValueError) as error:
            self.log_error("%s", error)
            self.send_json({"error": "Không đọc hoặc chạy được bài. Xem chi tiết trong terminal."}, 500)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--open", action="store_true", help="Tự mở trình duyệt sau khi máy chủ sẵn sàng.")
    args = cli.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), LibraryHandler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Local {url}", flush=True)
        if args.open:
            threading.Timer(0.35, webbrowser.open, args=[url]).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
