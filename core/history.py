"""快照式撤销/重做历史栈（无 Qt 依赖）。

每个会修改会话状态的动作记录"改之前"与"改之后"两份快照：
- 页对象与盖章记录按引用共享，不深拷像素数组；
- 撤销/重做共用同一份状态还原路径，动作中途异常可整体回滚。
"""

from __future__ import annotations

from dataclasses import dataclass

from .document import Page, PageState
from .session import RECORD_FIELDS, Session, StampRecord

UNDO_LIMIT = 50


@dataclass
class Snapshot:
    """一份可完整还原的会话状态。页与记录都存对象引用 + 字段值，不深拷像素。"""

    pages: list[Page]
    page_state: list[PageState]
    stamps: dict[int, list[tuple[StampRecord, tuple]]]
    current: int


def capture_snapshot(session: Session, current: int) -> Snapshot:
    """捕获当前会话状态快照。"""
    pages = list(session.doc.pages)
    return Snapshot(
        pages=pages,
        page_state=[p.state() for p in pages],
        stamps={
            i: [(r, tuple(getattr(r, f) for f in RECORD_FIELDS)) for r in recs]
            for i, recs in session.stamps.items()
        },
        current=current,
    )


def restore_snapshot(session: Session, snap: Snapshot) -> int:
    """把快照写回会话，返回快照记录的当前页码。"""
    session.doc.pages = list(snap.pages)
    for page, state in zip(snap.pages, snap.page_state, strict=True):
        page.restore(state)
    restored: dict[int, list[StampRecord]] = {}
    for index, entries in snap.stamps.items():
        recs = []
        for rec, values in entries:
            for field, value in zip(RECORD_FIELDS, values, strict=True):
                setattr(rec, field, value)
            recs.append(rec)
        if recs:
            restored[index] = recs
    session.stamps = restored
    return snap.current


class HistoryStack:
    """有界撤销/重做栈。"""

    def __init__(self, limit: int = UNDO_LIMIT):
        self.limit = max(1, int(limit))
        self.undo_stack: list[tuple[str, Snapshot, Snapshot]] = []
        self.redo_stack: list[tuple[str, Snapshot, Snapshot]] = []

    @property
    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    @property
    def undo_label(self) -> str | None:
        return self.undo_stack[-1][0] if self.undo_stack else None

    @property
    def redo_label(self) -> str | None:
        return self.redo_stack[-1][0] if self.redo_stack else None

    def push(self, label: str, before: Snapshot, after: Snapshot) -> None:
        self.undo_stack.append((label, before, after))
        del self.undo_stack[: -self.limit]
        self.redo_stack.clear()

    def pop_undo(self) -> tuple[str, Snapshot] | None:
        if not self.undo_stack:
            return None
        label, before, after = self.undo_stack.pop()
        self.redo_stack.append((label, before, after))
        return label, before

    def pop_redo(self) -> tuple[str, Snapshot] | None:
        if not self.redo_stack:
            return None
        label, before, after = self.redo_stack.pop()
        self.undo_stack.append((label, before, after))
        return label, after

    def clear(self) -> None:
        self.undo_stack.clear()
        self.redo_stack.clear()
