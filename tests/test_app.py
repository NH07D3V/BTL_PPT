"""Kiểm thử ứng dụng web (`app.server`, `app.runners`, `app.vault`) và toàn vẹn kho tàng."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import threading
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

from app.runners import RUNNERS
from app.server import (
    ASSETS,
    InvalidInput,
    LibraryHandler,
    find_lesson,
    find_simulation,
    load_catalog,
    load_simulations,
    read_run_inputs,
    read_source,
)
from app.vault import load_vault


def test_catalog_simulations_and_vault_integrity():
    catalog = load_catalog()
    assert len(catalog) == 6
    lesson_ids = {entry["id"] for chapter in catalog for entry in chapter["lessons"]}
    assert len(lesson_ids) == 40

    simulations = load_simulations()
    sim_ids = {entry["id"] for entry in simulations}
    assert len(sim_ids) == 12

    vault = load_vault()
    items = vault["items"]
    assert vault["counts"]["total"] == len(items) == 32
    assert vault["counts"]["algorithm"] + vault["counts"]["formula"] + vault["counts"]["theorem"] == len(items)

    seen_ids: set[str] = set()
    for item in items:
        assert item["id"] not in seen_ids
        seen_ids.add(item["id"])
        assert item["title"] and item["summary"] and item["formulas"]
        assert item["symbols"], f"Mục kho tàng {item['id']} thiếu liên kết hàm."
        for ref in item["symbols"]:
            snippet = read_source(ref)
            assert snippet["symbol"] == ref["symbol"]
            assert snippet["line"] >= 1
            assert ref["symbol"] in snippet["code"]
        if lesson_id := item.get("lesson"):
            assert lesson_id in lesson_ids, f"Bài học không tồn tại: {lesson_id}"
            find_lesson(lesson_id)
        if sim_id := item.get("simulation"):
            assert sim_id in sim_ids, f"Mô phỏng không tồn tại: {sim_id}"
            find_simulation(sim_id)


def test_read_source_blocks_path_traversal():
    with pytest.raises(ValueError):
        read_source({"file": "../README.md", "symbol": "foo"})
    with pytest.raises(ValueError):
        read_source({"file": "pyproject.toml", "symbol": "foo"})
    with pytest.raises(ValueError):
        read_source({"file": "src/mlmath/ch1.py", "symbol": "nonexistent_symbol_xyz"})


def test_read_run_inputs_rejects_invalid_types_and_bounds():
    fields = [
        {"id": "x", "label": "X", "type": "number", "min": -5, "max": 5, "default": 1.0},
        {"id": "n", "label": "N", "type": "integer", "min": 1, "max": 100, "default": 10},
        {"id": "mode", "label": "Mode", "type": "select", "default": "a",
         "options": [{"value": "a", "label": "A"}, {"value": "b", "label": "B"}]},
    ]
    assert read_run_inputs(fields, {}) == {"x": 1.0, "n": 10, "mode": "a"}
    with pytest.raises(InvalidInput):
        read_run_inputs(fields, {"unknown": 1})
    with pytest.raises(InvalidInput):
        read_run_inputs(fields, {"x": float("nan")})
    with pytest.raises(InvalidInput):
        read_run_inputs(fields, {"n": True})
    with pytest.raises(InvalidInput):
        read_run_inputs(fields, {"n": 2.5})
    with pytest.raises(InvalidInput):
        read_run_inputs(fields, {"mode": "invalid"})


def test_all_registered_assets_exist():
    for route, (path, _) in ASSETS.items():
        assert path.is_file(), f"Thiếu tệp tĩnh cho route {route}: {path}"


def test_http_endpoints_end_to_end():
    server = ThreadingHTTPServer(("127.0.0.1", 0), LibraryHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Trang chủ & tài nguyên ThreeUI
        for path in ("/", "/library.css", "/library.js", "/threeui/threeui.css",
                     "/threeui/constellation-field.js", "/threeui/sources/interface-lines.html"):
            with urlopen(base + path, timeout=5) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 0

        # API catalog, simulations, vault
        with urlopen(base + "/api/vault", timeout=5) as resp:
            vault = json.loads(resp.read().decode("utf-8"))
            assert vault["counts"]["total"] == 32

        # API trích mã nguồn cho Kho tàng (kể cả integration/pipeline.py)
        qs = urlencode({"file": "integration/pipeline.py", "symbol": "run_mini_pipeline"})
        with urlopen(base + "/api/source?" + qs, timeout=5) as resp:
            snippet = json.loads(resp.read().decode("utf-8"))
            assert snippet["symbol"] == "run_mini_pipeline"
            assert "def run_mini_pipeline" in snippet["code"]

        # API chạy bài học bằng POST
        req = Request(
            base + "/api/lessons/ch5_optimization/04-boat/run",
            data=json.dumps({"x": 6.0, "y": 5.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            assert "geometry" in result
            assert result["geometry"]["point"] == pytest.approx([4.0, 3.0], abs=1e-4)

        # Kiểm tra mã lỗi 400 / 404
        with pytest.raises(HTTPError) as exc_bad:
            urlopen(base + "/api/source?file=src/mlmath/ch1.py", timeout=5)
        assert exc_bad.value.code == 400

        with pytest.raises(HTTPError) as exc_404:
            urlopen(base + "/api/source?file=../README.md&symbol=x", timeout=5)
        assert exc_404.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_every_runner_registered_is_callable():
    assert len(RUNNERS) >= 40
    for name, fn in RUNNERS.items():
        assert callable(fn), f"Runner {name} không gọi được."


def test_build_static_site_outputs_complete_bundle(tmp_path):
    from app.build_static import build_static_site

    out = tmp_path / "site"
    stats = build_static_site(out)
    assert stats["lessons"] == 40
    assert stats["simulations"] == 12
    assert stats["vault_items"] == 32
    assert stats["sources"] >= 50
    assert (out / "static-solvers.js").is_file()

    index_html = (out / "index.html").read_text(encoding="utf-8")
    assert '<meta name="mlmath-mode" content="static">' in index_html
    assert (out / ".nojekyll").is_file()
    assert (out / "threeui" / "sources" / "interface-lines.html").is_file()
    assert (out / "api" / "catalog.json").is_file()
    assert (out / "api" / "simulations.json").is_file()
    assert (out / "api" / "vault.json").is_file()
    assert (out / "api" / "sources.json").is_file()
    assert (out / "api" / "runs" / "finite-difference.json").is_file()
    assert (out / "api" / "runs" / "transport.json").is_file()
    assert (out / "api" / "runs" / "wald-coverage-data.json").is_file()
    assert (out / "api" / "runs" / "distributions-20000.json").is_file()
    assert (out / "api" / "runs" / "lessons" / "ch5_optimization" / "04-boat.json").is_file()


def test_all_12_interactive_simulations_and_edge_edits():
    # Chạy toàn bộ 12 mô phỏng ở giá trị mặc định và các ca sửa số biên (suy biến, phân kỳ, song song...)
    for sim in load_simulations():
        manifest, _ = find_simulation(sim["id"])
        defaults = read_run_inputs(manifest.get("inputs", []), {})
        res = RUNNERS[manifest["runner"]](**defaults)
        json.dumps(res, ensure_ascii=False, allow_nan=False)

    edge_cases = [
        ("sim_matrix_param", {"m": 1.0, "scale": 2.0}),
        ("sim_matrix_param", {"m": -2.0, "scale": 1.0}),
        ("sim_linear_system_2x2", {"a11": 2, "a12": 1, "b1": 5, "a21": 4, "a22": 2, "b2": 7}),
        ("sim_linear_system_2x2", {"a11": 2, "a12": 1, "b1": 5, "a21": 4, "a22": 2, "b2": 10}),
        ("sim_norm_balls", {"p": 1.0, "x1": 0.5, "x2": 0.5}),
        ("sim_norm_balls", {"p": 20.0, "x1": -2.0, "x2": 3.0}),
        ("sim_eigen_2x2", {"a": 4.0, "b": 4.0, "c": 3.0, "power": 3}),
        ("sim_taylor_approx", {"fn": "log", "x0": -1.0, "dx": 1.5}),
        ("sim_bayes_diagnostic", {"prevalence": 20.0, "sensitivity": 99.0, "specificity": 99.5}),
        ("sim_gd_contour", {"lr": 0.5, "momentum": 0.9, "kappa": 15.0, "x1": -3.0, "x2": 3.0}),
        ("sim_map_vs_mle", {"n": 20, "successes": 50, "alpha": 1.0, "beta": 1.0}),
    ]
    for name, kwargs in edge_cases:
        res = RUNNERS[name](**kwargs)
        json.dumps(res, ensure_ascii=False, allow_nan=False)
