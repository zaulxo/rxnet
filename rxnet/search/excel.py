"""Excel workbook of one rxnet run: 4 sheets, built into every network run.

  Molecules (Graph) (or Routes when routes are present)
  All reactions   every proposal (also rejected, held back, replaced by repair, AiZynthFinder steps not used)
  Settings        the full effective configuration, the bought list, model, seeds, prompt hashes
  Summary         counts per status, graph summary, stop reason, cost, run time
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

RULE_MATCH_NOTE = "hints make matches more likely; not evidence"


def _sheet(ws, header: Sequence[str], rows: List[Dict], widths: Dict[str, int] = None, notes: Dict[str, str] = None):
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    ws.append(list(header))
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDE6F0")
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if notes and c.value in notes:
            c.comment = Comment(notes[c.value], "rxnet")
    for r in rows:
        ws.append([_cell(r.get(h)) for h in header])
    ws.freeze_panes = "A2"
    for i, h in enumerate(header, 1):
        col = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[col].width = (widths or {}).get(h, min(60, max(10, len(str(h)) + 2)))


def _cell(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float, str)):
        return v
    if isinstance(v, (list, tuple, set)):
        return "; ".join(str(x) for x in v)
    return str(v)


def write_workbook(path: str, routes: List[Dict], route_cols: Sequence[str], reactions: List[Dict],
                   reaction_cols: Sequence[str], settings: List[Dict], summary: List[Dict],
                   nodes: Optional[List[Dict]] = None, node_cols: Optional[Sequence[str]] = None) -> str:
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    if not routes and nodes is not None and node_cols is not None:
        ws.title = "Molecules (Graph)"
        _sheet(ws, node_cols, nodes, widths={"smiles": 36, "name": 28})
    else:
        ws.title = "Routes"
        _sheet(ws, route_cols, routes, widths={"route": 120, "feedstocks": 40})
    _sheet(wb.create_sheet("All reactions"), reaction_cols, reactions,
           widths={"equation": 70, "reason": 50, "deciding argument": 60, "molecule": 22, "proposer families": 28},
           notes={"DORAnet rule match (info)": RULE_MATCH_NOTE})
    _sheet(wb.create_sheet("Settings"), ["section", "key", "value"], settings, widths={"key": 40, "value": 90})
    _sheet(wb.create_sheet("Summary"), ["item", "value"], summary, widths={"item": 45, "value": 40})
    wb.save(path)
    return path
