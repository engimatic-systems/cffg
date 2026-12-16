"""Repo hygiene: modular documentation layout, budgets, and todo-note discipline."""

from __future__ import annotations

from pathlib import Path
import re
import sys


REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))

import check_docs


def test_modular_doc_layout_and_line_budgets():
    errors = check_docs.check_layout_and_budgets(REPO)
    assert not errors, (
        "Documentation layout or line-budget violation:\n  - "
        + "\n  - ".join(errors)
        + "\nSee AGENTS.md 'Document policy & style budgets'."
    )


def test_open_ticket_badges_are_not_closed():
    errors = check_docs.check_open_ticket_badges(REPO)
    assert not errors, "Stale 🚧 ticket badges in docs:\n  - " + "\n  - ".join(errors)


def test_svg_diagrams_are_fresh():
    errors = check_docs.check_svg_assets(REPO)
    assert not errors, "\n  - ".join(errors)


def test_todo_notes_name_their_ticket():
    """Every note in docs/todo-notes must reference a tk ticket id (or state none yet)."""
    tickets = {ticket.stem for ticket in (REPO / ".tickets").glob("*.md")}
    for note in (REPO / "docs" / "todo-notes").glob("*.md"):
        text = note.read_text()
        references = re.findall(r"\b[\w]+-[\w]+\b", text)
        assert tickets.intersection(references) or re.search(r"Ticket:\*?\*? *none", text), (
            f"{note.name}: no ticket reference — file one or state 'Ticket: none yet'"
        )
