"""Chạy thư viện bài toán trên 127.0.0.1 bằng python -m app.server."""

from __future__ import annotations

import argparse
import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

from app.runners import RUNNERS

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ROOT / "chapters"
STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": (STATIC / "index.html", "text/html; charset=utf-8"),
    "/library.css": (STATIC / "library.css", "text/css; charset=utf-8"),
    "/library.js": (STATIC / "library.js", "text/javascript; charset=utf-8"),
    "/figures/distributions.png": (ROOT / "docs" / "ch4_distribution_comparison.png", "image/png"),
}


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


def read_source(reference: dict) -> dict:
    """Tìm hàm theo tên để mã hiển thị tự cập nhật khi số dòng thay đổi."""
    file = (ROOT / reference["file"]).resolve()
    roots = (ROOT / "src" / "mlmath", CHAPTERS, ROOT / "tests")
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


class LibraryHandler(BaseHTTPRequestHandler):
    def send_data(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'",
        )
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data: dict | list, status: int = 200) -> None:
        self.send_data(
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status,
        )

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ASSETS:
            file, content_type = ASSETS[path]
            self.send_data(file.read_bytes(), content_type)
        elif path == "/api/catalog":
            self.serve_api(load_catalog)
        elif path.startswith("/api/lessons/"):
            self.serve_api(lambda: self.lesson_detail(path.removeprefix("/api/lessons/")))
        else:
            self.send_json({"error": "Không tìm thấy trang này."}, 404)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path.startswith("/api/lessons/") and path.endswith("/run"):
            lesson_id = path.removeprefix("/api/lessons/").removesuffix("/run")
            if self.headers.get("Content-Length", "0") != "0":
                self.send_json({"error": "Bản thử dùng dữ liệu mẫu của bài."}, 400)
                return
            self.serve_api(lambda: RUNNERS[find_lesson(lesson_id)[1]["runner"]]())
        else:
            self.send_json({"error": "Không tìm thấy thao tác này."}, 404)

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
        }

    def serve_api(self, action) -> None:
        try:
            self.send_json(action())
        except KeyError as error:
            self.log_error("Bài hoặc hàm giải không có: %s", error)
            self.send_json({"error": "Không tìm thấy bài toán hoặc hàm giải."}, 404)
        except (ArithmeticError, ImportError, OSError, ValueError) as error:
            self.log_error("%s", error)
            self.send_json({"error": "Không đọc hoặc chạy được bài. Xem chi tiết trong terminal."}, 500)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8765)
    args = cli.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), LibraryHandler) as server:
        print(f"Local http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
