"""Xuất toàn bộ ứng dụng web thành site tĩnh chạy trực tiếp trên GitHub Pages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from mlmath.ch6 import ci_proportion

from app.runners import RUNNERS
from app.server import (
    STATIC,
    find_lesson,
    find_simulation,
    load_catalog,
    load_simulations,
    read_run_inputs,
    read_source,
)
from app.vault import load_vault


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )


def build_static_site(out_dir: Path) -> dict[str, int]:
    """Xây dựng toàn bộ site tĩnh vào `out_dir` (hỗ trợ GitHub Pages & static hosting)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sao chép tài nguyên tĩnh và gắn cờ static-mode vào index.html
    for item in STATIC.iterdir():
        target = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        elif item.name == "index.html":
            html = item.read_text(encoding="utf-8")
            marker = '<meta name="viewport" content="width=device-width, initial-scale=1">'
            injected = marker + '\n  <meta name="mlmath-mode" content="static">'
            if marker not in html:
                raise ValueError("Không tìm thấy thẻ viewport trong index.html để chèn cờ static.")
            target.write_text(html.replace(marker, injected, 1), encoding="utf-8")
        else:
            shutil.copy2(item, target)

    # Tắt xử lý Jekyll trên GitHub Pages
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # 2. Xuất catalog, simulations, vault
    api = out_dir / "api"
    catalog = load_catalog()
    simulations = load_simulations()
    vault = load_vault()
    _write_json(api / "catalog.json", catalog)
    _write_json(api / "simulations.json", simulations)
    _write_json(api / "vault.json", vault)

    # 3. Xuất toàn bộ mã nguồn hàm dùng trong Kho tàng
    sources_map: dict[str, dict] = {}
    for item in vault["items"]:
        for ref in item["symbols"]:
            key = f"{ref['file']}::{ref['symbol']}"
            if key not in sources_map:
                sources_map[key] = read_source(ref)
    _write_json(api / "sources.json", sources_map)

    # 4. Xuất chi tiết và kết quả chạy mẫu cho 40 bài học
    lesson_count = 0
    for chapter in catalog:
        for entry in chapter["lessons"]:
            lesson_id = entry["id"]
            ch_meta, lesson, directory = find_lesson(lesson_id)
            detail = {
                "id": lesson_id,
                "chapter": ch_meta["title"],
                "title": lesson["title"],
                "kind": lesson["kind"],
                "runner": lesson["runner"],
                "problem": (directory / "problem.md").read_text(encoding="utf-8"),
                "solution": (directory / "solution.md").read_text(encoding="utf-8"),
                "sources": [read_source(ref) for ref in lesson["sources"]],
                "inputs": lesson.get("inputs", []),
            }
            ch_slug, slug = lesson_id.split("/")
            _write_json(api / "lessons" / ch_slug / f"{slug}.json", detail)

            defaults = read_run_inputs(lesson.get("inputs", []), {})
            run_result = {**RUNNERS[lesson["runner"]](**defaults), "inputs": defaults}
            _write_json(api / "runs" / "lessons" / ch_slug / f"{slug}.json", run_result)
            lesson_count += 1

    # 5. Xuất chi tiết 4 mô phỏng
    for sim in simulations:
        sim_id = sim["id"]
        manifest, directory = find_simulation(sim_id)
        content: dict[str, str] = {}
        for section in ("problem", "solution"):
            md_path = directory / f"{section}.md"
            if md_path.is_file():
                content[section] = md_path.read_text(encoding="utf-8")
        detail = {
            **manifest,
            **content,
            "id": sim_id,
            "sources": [read_source(ref) for ref in manifest["sources"]],
        }
        _write_json(api / "simulations" / f"{sim_id}.json", detail)

    # 6. Xuất dữ liệu precomputed cho các mô phỏng/bài tương tác tham số rời rạc & seed cố định
    runs_dir = api / "runs"

    # 6a. Sai phân số (16 bước log10 từ -16 đến -1)
    fd_map = {}
    for exp in range(-16, 0):
        fd_map[str(exp)] = {
            **RUNNERS["finite_difference_error"](exponent=exp),
            "inputs": {"exponent": exp},
        }
    _write_json(runs_dir / "finite-difference.json", fd_map)

    # 6b. Bài toán vận tải (3 ca: balanced, surplus, shortage)
    transport_map = {
        case: {**RUNNERS["transport"](case=case), "inputs": {"case": case}}
        for case in ("balanced", "surplus", "shortage")
    }
    _write_json(runs_dir / "transport.json", transport_map)

    # 6c. Độ phủ khoảng Wald (10.000 lượt giống hệt rng(2027) + bảng cận cho 3 kiểu khoảng)
    n_wald = 100
    p_wald = 0.6
    conf_wald = 0.95
    successes = np.random.default_rng(2027).binomial(n_wald, p_wald, size=10_000).tolist()
    bounds_map = {
        alt: [
            list(ci_proportion(count, n_wald, confidence=conf_wald, alternative=alt))
            for count in range(n_wald + 1)
        ]
        for alt in ("two-sided", "less", "greater")
    }
    _write_json(
        runs_dir / "wald-coverage-data.json",
        {"n": n_wald, "p": p_wald, "confidence": conf_wald, "successes": successes, "bounds": bounds_map},
    )

    # 6d. Năm phân phối mặc định 20.000 mẫu (đúng Python seed=42)
    _write_json(
        runs_dir / "distributions-20000.json",
        {**RUNNERS["distributions"](size=20_000), "inputs": {"size": 20_000}},
    )

    return {
        "lessons": lesson_count,
        "simulations": len(simulations),
        "vault_items": len(vault["items"]),
        "sources": len(sources_map),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("_site"), help="Thư mục xuất site tĩnh.")
    args = parser.parse_args()
    stats = build_static_site(args.out.resolve())
    print(
        f"Static site built at {args.out.resolve()} "
        f"({stats['lessons']} lessons, {stats['simulations']} simulations, "
        f"{stats['vault_items']} vault items, {stats['sources']} source snippets)",
        flush=True,
    )


if __name__ == "__main__":
    main()
