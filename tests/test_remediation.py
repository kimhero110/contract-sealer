"""全面整改回归测试：流式导出、混 DPI 骑缝章、批量子种子、原子写/防覆盖、无 Qt 历史栈与 .sealog 重放。"""

import json
from pathlib import Path

import numpy as np
import pytest

from core.cli import main as cli_main
from core.datestamp import KIND_DATE, ink_width_mm, render_date_ink
from core.document import A4_H_MM, A4_W_MM, Document, Page, mm_to_px, px_to_mm
from core.export import ExportOptions, export_pdf
from core.extract import extract_ink
from core.history import HistoryStack, capture_snapshot, restore_snapshot
from core.paths import atomic_write_text
from core.perforation import (
    SIDE_LEFT,
    SIDE_RIGHT,
    PerforationSpec,
    assemble_preview,
    plan_perforation,
)
from core.randomize import RandomSpec
from core.seal import Seal
from core.session import (
    BatchJob,
    ExportCancelled,
    Session,
    batch_stamp,
    load_library,
    replay_sealog,
)
from core.template import save_template

FIX = Path("tests/fixtures")


@pytest.fixture(scope="module")
def seal() -> Seal:
    return Seal(name="公章", kind="seal", image=extract_ink(FIX / "seal_company.png"), phys_mm=40.0)


def _page_at_dpi(dpi: int) -> Page:
    w = round(A4_W_MM / 25.4 * dpi)
    h = round(A4_H_MM / 25.4 * dpi)
    return Page(image=np.full((h, w, 3), 255, dtype=np.uint8), phys_w_mm=A4_W_MM, phys_h_mm=A4_H_MM)


# ── 阶段一：流式导出 / 混 DPI 骑缝章 / 批量子种子 ──


def test_export_pdf_streams_generator_and_cleans_up_on_cancel(tmp_path):
    pages = [_page_at_dpi(100) for _ in range(3)]
    yielded = 0

    def gen():
        nonlocal yielded
        for p in pages:
            yielded += 1
            yield p.image

    out = export_pdf(pages, gen(), tmp_path / "stream.pdf", {"seed": 1}, ExportOptions("jpeg", 85))
    assert out.exists() and yielded == 3
    assert out.with_suffix(".sealog").exists()

    def gen_cancel():
        yield pages[0].image
        raise ExportCancelled()

    with pytest.raises(ExportCancelled):
        export_pdf(pages, gen_cancel(), tmp_path / "cancelled.pdf", {"seed": 1})
    assert not (tmp_path / "cancelled.pdf").exists()
    assert not (tmp_path / "cancelled.sealog").exists()
    assert list(tmp_path.glob("*.tmp*")) == []


@pytest.mark.parametrize("side", [SIDE_RIGHT, SIDE_LEFT])
def test_mixed_dpi_perforation_preserves_physical_width_and_inset(side, seal):
    pages = [_page_at_dpi(300), _page_at_dpi(150), _page_at_dpi(200)]
    spec = PerforationSpec(
        diameter_mm=40.0,
        side=side,
        inset_mm=2.0,
        width_jitter=0.2,
        offset_jitter_mm=0.0,
        rot_jitter_deg=0.0,
        seed=17,
        auto_edge=False,
    )
    placements = plan_perforation(seal.image, pages, [0, 1, 2], spec)

    # 各页切片物理宽度之和恒等于 40mm（±0.5mm，允许 150DPI 整数像素舍入）
    total_mm = sum(px_to_mm(pl.slice_rgba.shape[1], pages[pl.page_index].dpi) for pl in placements)
    assert abs(total_mm - 40.0) < 0.5

    # 每页贴边内缩精确等于 inset_mm
    for pl in placements:
        page = pages[pl.page_index]
        w_mm = px_to_mm(pl.slice_rgba.shape[1], page.dpi)
        if side == SIDE_RIGHT:
            assert pl.right_edge_mm == pytest.approx(page.phys_w_mm - 2.0, abs=1e-6)
        else:
            left_edge_mm = pl.right_edge_mm - w_mm
            assert left_edge_mm == pytest.approx(2.0, abs=1e-6)

    # 拼合预览统一归一化到参考页 DPI，总宽应与 40mm@300DPI 接近
    preview = assemble_preview(placements, pages[0].dpi, pad_mm=0.0)
    expected_px = round(mm_to_px(40.0, pages[0].dpi))
    assert abs(preview.shape[1] - expected_px) <= 6


def test_batch_perforation_seed_differs_from_template_stamp_and_reproduces(tmp_path, seal):
    lib = tmp_path / "lib"
    seal.save(lib)
    seals = load_library(lib)
    tpl = [{"seal_name": "公章", "kind": "seal", "rel_x": 0.6, "rel_y": 0.8, "size_mm": 40.0}]
    spec = RandomSpec(angle_deg=3.0, tone=0.15, dust=0.25)

    def run(out_dir: Path) -> dict:
        job = BatchJob(
            paths=[str(FIX / "1.jpg")],
            template_entries=tpl,
            seals_by_name=seals,
            out_dir=out_dir,
            perforation_seal=seal,
            random_spec=spec,
            seed=42,
        )
        res = batch_stamp(job)
        assert len(res) == 1 and res[0].ok and res[0].output is not None
        return json.loads(res[0].output.with_suffix(".sealog").read_text(encoding="utf-8"))

    log_a = run(tmp_path / "a")
    log_b = run(tmp_path / "b")
    stamp_rnd = next(s["random"] for s in log_a["stamps"] if s["kind"] == "seal")
    perf_rnd = log_a["perforations"][0]["applied"]
    assert stamp_rnd != perf_rnd
    assert log_a["perforations"] == log_b["perforations"]
    assert log_a["stamps"] == log_b["stamps"]


# ── 阶段二：原子写 / 模板防覆盖 / 缩略图真实 DPI ──


def test_template_overwrite_guard_and_atomic_write(tmp_path):
    entries = [{"seal_name": "公章", "kind": "seal", "rel_x": 0.5, "rel_y": 0.5, "size_mm": 40.0}]
    p1 = save_template(tmp_path, "末页(1)", entries)
    with pytest.raises(FileExistsError):
        save_template(tmp_path, "末页 1", entries)  # slug 冲突，默认拒绝覆盖
    p2 = save_template(tmp_path, "末页 1", entries, overwrite=True)
    assert p1 == p2

    target = tmp_path / "sub" / "hello.txt"
    atomic_write_text(target, "你好")
    assert target.read_text(encoding="utf-8") == "你好"
    assert list(target.parent.glob("*.tmp*")) == []


def test_from_images_thumbnail_uses_real_page_dpi(tmp_path):
    from PIL import Image

    p_lo = tmp_path / "lo.png"
    p_hi = tmp_path / "hi.png"
    Image.fromarray(np.full((1414, 1000, 3), 255, dtype=np.uint8)).save(p_lo)
    Image.fromarray(np.full((4242, 3000, 3), 255, dtype=np.uint8)).save(p_hi)

    doc = Document.from_images([p_lo, p_hi])
    t0 = doc.pages[0].thumbnail()
    t1 = doc.pages[1].thumbnail()
    assert abs(t0.shape[1] - t1.shape[1]) <= 2
    doc.close()


# ── 阶段三：无 Qt 历史栈 ──


def test_history_stack_undo_redo_without_qt(seal):
    doc = Document.from_images([FIX / "1.jpg"])
    session = Session(doc, seed=9)
    history = HistoryStack(limit=2)

    before = capture_snapshot(session, 0)
    session.add_stamp(0, seal, 100.0, 100.0, RandomSpec(0, 0, 0))
    after = capture_snapshot(session, 0)
    history.push("落章", before, after)

    assert history.can_undo and history.undo_label == "落章"
    popped = history.pop_undo()
    assert popped is not None
    restore_snapshot(session, popped[1])
    assert session.stamp_count() == 0

    assert history.can_redo and history.redo_label == "落章"
    redone = history.pop_redo()
    assert redone is not None
    restore_snapshot(session, redone[1])
    assert session.stamp_count() == 1
    session.close()


# ── 阶段四：.sealog 重放闭环（API + CLI）──


def test_replay_sealog_reproduces_pixel_identical_output(tmp_path, seal):
    lib = tmp_path / "lib"
    seal.save(lib)
    seals = load_library(lib)

    # 用 2 页 PDF 源文件做端到端导出 → replay 验证（含普通章 + 日期戳 + 骑缝章）
    src_pdf = tmp_path / "contract.pdf"
    base_pages = [_page_at_dpi(150), _page_at_dpi(150)]
    export_pdf(base_pages, [p.image for p in base_pages], src_pdf, {"seed": 0}, ExportOptions("png"))

    spec = RandomSpec(angle_deg=2.5, tone=0.1, dust=0.2)
    session = Session(Document.open(src_pdf), seed=123)
    session.add_stamp(0, seal, 95.0, 140.0, spec, rotation_deg=12.0, opacity=0.9)
    date_ink = render_date_ink("2026-09-11", height_mm=4.5, dpi=session.doc.pages[0].dpi)
    date_seal = Seal(name="2026-09-11", kind=KIND_DATE, image=date_ink, phys_mm=ink_width_mm(date_ink, 4.5))
    session.add_stamp(0, date_seal, 120.0, 180.0, spec)
    session.add_perforation(seal, spec, seed=77)

    first_pdf = session.export(tmp_path / "first.pdf", spec, ExportOptions("png"))
    first_sealog = first_pdf.with_suffix(".sealog")
    session.close()

    # 1) API 重放
    replayed_pdf = replay_sealog(first_sealog, seals, out_path=tmp_path / "replayed.pdf")
    d1 = Document.open(first_pdf)
    d2 = Document.open(replayed_pdf)
    assert len(d1.pages) == len(d2.pages) == 2
    for p1, p2 in zip(d1.pages, d2.pages, strict=True):
        assert np.array_equal(p1.image, p2.image)
    d1.close()
    d2.close()

    # 2) CLI 重放
    cli_out = tmp_path / "cli_replayed.pdf"
    code = cli_main(["--library", str(lib), "replay", str(first_sealog), "--out", str(cli_out)])
    assert code == 0 and cli_out.exists()
