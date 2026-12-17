"""纸边校准控制器：四点把手透视拉正、手动尺寸校准、自动纸边检测。

从 MainWindow 拆出，集中管理校准相关的交互与坐标换算，主窗口只做薄委托。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtWidgets import QDialog, QMessageBox

from app.dialogs import CalibrateDialog, WarpPreviewDialog
from core.autocal import (
    auto_calibrate_page,
    initial_quad,
    map_points_through,
    quad_aspect,
    warp_to_a4,
)
from core.document import (
    ASPECT_A_SERIES,
    ASPECT_TOLERANCE,
    Page,
    calibrate_paper_edge,
    mm_to_px,
    px_to_mm,
)

if TYPE_CHECKING:
    from app.main_window import MainWindow


class CalibrationController:
    """绑定到一个 MainWindow，负责全部校准交互。"""

    def __init__(self, win: MainWindow):
        self._win = win

    def start_four_point(self) -> None:
        """四点纸边校准：自动检测纸面四角作为初值，用户拖把手微调。"""
        win = self._win
        if win.doc is None or win.current_page < 0:
            return
        page = win.doc.pages[win.current_page]
        quad_px, detected = initial_quad(page.image)
        dpi = page.dpi
        pts_mm = [(px_to_mm(float(x), dpi), px_to_mm(float(y), dpi)) for x, y in quad_px]
        win.canvas.start_quad_adjust(pts_mm)
        source = "已自动检测到纸面四角" if detected else "未检测到纸边，先给了个默认框"
        win.info_label.setText(
            f"四点校准：{source}。拖动蓝色把手贴住纸的四个角，"
            "拖空白处可平移、滚轮缩放，方向键微调 0.1mm。\n"
            "完成后点画布底部的「✓ 完成校准」，或按回车；取消点「✕ 取消」或按 Esc。"
        )

    def on_quad_changed(self, pts_mm: list) -> None:
        """拖动中实时提示长宽比：偏离 A 系纸的 √2 通常意味着角点没贴准。"""
        win = self._win
        if win.doc is None or win.current_page < 0:
            return
        dpi = win.doc.pages[win.current_page].dpi
        quad_px = np.array(
            [[mm_to_px(x, dpi), mm_to_px(y, dpi)] for x, y in pts_mm],
            dtype=np.float32,
        )
        ratio = quad_aspect(quad_px)
        deviation = abs(ratio - ASPECT_A_SERIES) / ASPECT_A_SERIES
        ok = deviation <= ASPECT_TOLERANCE
        verdict = "接近 A 系纸" if ok else "偏离 A 系纸，检查角点是否贴准"
        win.info_label.setText(
            f"当前框选长宽比 {ratio:.3f}（A 系纸为 {ASPECT_A_SERIES:.3f}）——{verdict}。\n"
            "点「✓ 完成校准」或按回车确认，「✕ 取消」或 Esc 取消。"
        )
        win.canvas.set_quad_hint(
            f"纸面比例 {ratio:.3f}　" + ("✓ 接近 A 系纸" if ok else "⚠ 偏离 A 系纸")
        )

    def on_quad_cancelled(self) -> None:
        self._win.info_label.setText("已取消四点校准")

    def on_quad_accepted(self, pts_mm: list) -> None:
        win = self._win
        page = win._active().doc.pages[win.current_page]
        old_dpi = page.dpi
        quad_px = np.array(
            [[mm_to_px(x, old_dpi), mm_to_px(y, old_dpi)] for x, y in pts_mm],
            dtype=np.float32,
        )
        # 先在副本上试变换，用户确认后再应用
        trial = Page(image=page.image, phys_w_mm=page.phys_w_mm, phys_h_mm=page.phys_h_mm)
        homography = warp_to_a4(trial, quad_px)
        if homography is None:
            QMessageBox.warning(
                win,
                "四点无效",
                "四个把手围成的区域太小（可能挤在一起或几乎共线），请拉开后再确认。",
            )
            return
        if WarpPreviewDialog(win, trial.image).exec() != QDialog.DialogCode.Accepted:
            return

        with win._command("四点纸边校准"):
            recs = win.stamps.get(win.current_page, [])
            new_dpi = trial.dpi
            if recs:
                old_pts = np.array(
                    [[mm_to_px(r.center_x_mm, old_dpi), mm_to_px(r.center_y_mm, old_dpi)] for r in recs],
                    dtype=np.float32,
                )
                for r, (nx, ny) in zip(recs, map_points_through(homography, old_pts), strict=True):
                    r.center_x_mm = px_to_mm(float(nx), new_dpi)
                    r.center_y_mm = px_to_mm(float(ny), new_dpi)
            page.image = trial.image
            page.phys_w_mm, page.phys_h_mm = trial.phys_w_mm, trial.phys_h_mm
            page.needs_calibration = False
            win.canvas.cancel_quad_adjust()
            win._on_page_changed(win.current_page, resync=False)
            win._refresh_page_thumbnail(win.current_page)
        win.info_label.setText("四点校准完成：页面已拉伸为标准 A4（210×297mm）")

    def manual_calibrate(self) -> None:
        win = self._win
        if win.doc is None:
            return
        page = win.doc.pages[max(win.current_page, 0)]
        dlg = CalibrateDialog(win, page.phys_w_mm, page.phys_h_mm)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        w_mm, h_mm, apply_all = dlg.values()
        with win._command("纸边校准"):
            for p in win.doc.pages if apply_all else [page]:
                calibrate_paper_edge(p, w_mm, h_mm)
            win._on_page_changed(win.current_page, resync=False)

    def auto_calibrate(self) -> None:
        win = self._win
        if win.doc is None:
            return
        ok, fail = 0, []
        with win._command("自动纸边检测"):
            for i, page in enumerate(win.doc.pages):
                if auto_calibrate_page(page):
                    ok += 1
                else:
                    fail.append(i + 1)
            win._on_page_changed(win.current_page, resync=False)
        msg = f"{ok} 页检测并校正成功。"
        if fail:
            msg += f"\n第 {fail} 页未检测到纸边，请改用手动校准。"
        QMessageBox.information(win, "自动纸边检测", msg)
