"""Undo/redo as a stack of window-state snapshots, capped by count and by memory."""
import copy


from .model import Sheet


def book_state(wb):
    """A detached copy of a workbook's sheets."""
    out = []
    for s in wb.sheets:
        t = Sheet(s.name)
        t.columns = [copy.copy(c) for c in s.columns]
        for c in t.columns:
            c.data = c.data.copy()
            c.text = dict(c.text)
            c.mask = set(getattr(c, "mask", ()))
        out.append(t)
    return {"sheets": out, "active": wb.active}


def restore_book(wb, state):
    wb.sheets = state["sheets"]
    wb.active = min(state["active"], len(wb.sheets) - 1)


def _size(state):
    if isinstance(state, dict) and "sheets" in state:
        return sum(c.data.nbytes + 64 * len(c.text) for s in state["sheets"] for c in s.columns) + 1024
    return 4096  # graph specs are small


class UndoStack:
    def __init__(self, limit=100, max_bytes=400 * 2 ** 20):
        self.limit, self.max_bytes = limit, max_bytes
        self.undo, self.redo = [], []

    def push(self, entry):
        """entry = (kind, name, state). Starting a new change clears the redo history."""
        self.undo.append(entry)
        self.redo.clear()
        self._trim()

    def _trim(self):
        del self.undo[:-self.limit]
        total = sum(_size(e[2]) for e in self.undo)
        while len(self.undo) > 1 and total > self.max_bytes:  # big workbooks: drop the oldest steps
            total -= _size(self.undo.pop(0)[2])

    def clear(self):
        self.undo.clear()
        self.redo.clear()

    def step(self, back, current):
        """Pop from undo (back=True) or redo; `current(kind, name)` gives the present state to swap in."""
        src, dst = (self.undo, self.redo) if back else (self.redo, self.undo)
        while src:
            kind, name, state = src.pop()
            now = current(kind, name)
            if now is None:
                continue  # its window was deleted
            dst.append((kind, name, now))
            return kind, name, state
        return None


