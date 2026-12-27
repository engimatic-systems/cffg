"""Repo hygiene: modular documentation layout, budgets, and todo-note discipline."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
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


def test_open_tickets_do_not_reference_deleted_docs(tmp_path: Path):
    errors = check_docs.check_open_ticket_doc_paths(REPO)
    assert not errors, "Open tickets reference deleted monolithic docs:\n  - " + "\n  - ".join(errors)

    tickets_dir = tmp_path / ".tickets"
    tickets_dir.mkdir()
    (tickets_dir / "cff-bad1.md").write_text(
        "---\nid: cff-bad1\nstatus: open\n---\n# Bad\n\nUpdate `docs/ARCHITECTURE.md` and `DERIVATIONS.md`.\n"
    )
    (tickets_dir / "cff-old1.md").write_text(
        "---\nid: cff-old1\nstatus: closed\n---\n# Closed\n\nHistorical `docs/ARCHITECTURE.md` note.\n"
    )
    (tickets_dir / "cff-good.md").write_text(
        "---\nid: cff-good\nstatus: in_progress\n---\n# Good\n\nSee `docs/architecture/README.md` and `docs/derivations/`.\n"
    )
    synthetic_errors = check_docs.check_open_ticket_doc_paths(tmp_path)
    assert len(synthetic_errors) == 2
    assert all("cff-bad1.md" in err for err in synthetic_errors)


def test_svg_diagrams_are_fresh():
    errors = check_docs.check_svg_assets(REPO)
    assert not errors, "\n  - ".join(errors)


def test_derivation_headers_and_architecture_heading_hierarchy(tmp_path: Path):
    assert not check_docs.check_derivation_headers(REPO)
    assert not check_docs.check_architecture_headings(REPO)
    assert not check_docs.check_quickstart_and_vocabularies(REPO)

    deriv_dir = tmp_path / "docs" / "derivations"
    deriv_dir.mkdir(parents=True)
    (deriv_dir / "D99-bad.md").write_text("# D99 — Missing Backlink and Summary Table\n\n## Formal\n")
    (deriv_dir / "D98-good.md").write_text(
        "[← Back to Derivations Index](README.md)\n\n# D98 — Good\n\n| Field | Summary |\n|---|---|\n| **Status** | Shipped |\n\n## Plain-English Intuition\n"
    )
    deriv_errors = check_docs.check_derivation_headers(tmp_path)
    assert len(deriv_errors) == 2
    assert all("D99-bad.md" in err for err in deriv_errors)

    arch_dir = tmp_path / "docs" / "architecture"
    arch_dir.mkdir(parents=True)
    (arch_dir / "bad-arch.md").write_text(
        "# Title\n\n### Orphan Top Section\n\n## 1. Main\n\n### Valid Child\n\n## Dependency and Interchange Policy\n\n### Appended At Bottom\n"
    )
    arch_errors = check_docs.check_architecture_headings(tmp_path)
    assert len(arch_errors) == 2
    assert "before the first ## section" in arch_errors[0]
    assert "terminal section" in arch_errors[1]


def test_todo_notes_name_their_ticket():
    """Every note in docs/todo-notes must reference a tk ticket id (or state none yet)."""
    tickets = {ticket.stem for ticket in (REPO / ".tickets").glob("*.md")}
    for note in (REPO / "docs" / "todo-notes").glob("*.md"):
        text = note.read_text()
        references = re.findall(r"\b[\w]+-[\w]+\b", text)
        assert tickets.intersection(references) or re.search(r"Ticket:\*?\*? *none", text), (
            f"{note.name}: no ticket reference — file one or state 'Ticket: none yet'"
        )


# The installed workbench cannot rely on a checkout, even through lazy imports.
_DOMAIN_MODULES = {
    "benchmarks", "environments", "examples", "experiments", "frame_regression",
    "gameworld", "glucose", "gym", "gymnasium", "oracles", "simglucose",
    "structure_fragments", "tests", "tools",
}


def _domain_module(name):
    return any(part in _DOMAIN_MODULES or part.lstrip("_").startswith("axiom")
               for part in name.split("."))


def _domain_references(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names if _domain_module(item.name))
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                name = f"{node.module or ''}.{item.name}"
                if _domain_module(name):
                    yield name
        elif isinstance(node, ast.ClassDef) and node.name.endswith(("Env", "Environment", "Simulator")):
            yield node.name
        elif isinstance(node, ast.FunctionDef) and node.name in {
            "object_persistence", "contact_causality", "agency", "run_patient", "run_cohort"
        }:
            yield node.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith("cffg.") and _domain_module(node.value):
                yield node.value


def test_wheel_source_keeps_simulators_and_domain_harnesses_out():
    root = REPO / "src/cffg"
    violations = {}
    for path in root.rglob("*.py"):
        module = ".".join(path.relative_to(root).with_suffix("").parts)
        found = sorted(set(_domain_references(path.read_text())))
        if _domain_module(module) or found:
            violations[module] = found
    assert not violations, violations


def test_scope_firewall_checks_indirect_and_local_reintroductions():
    assert _domain_module("models.experiments.demo")
    assert set(_domain_references("""
def run():
    from . import axiom_agent
    import tools.benchmarks.glucose
    return import_module('cffg.experiments.demo')
class DemoEnv: pass
def object_persistence(): pass
""")) == {".axiom_agent", "tools.benchmarks.glucose", "cffg.experiments.demo",
          "DemoEnv", "object_persistence"}


def test_tools_match_the_active_tools_index():
    doc = (REPO / "docs/architecture/tooling-and-studio.md").read_text()
    section = doc.split("## Active tools\n", 1)[1].split("\n## ", 1)[0]
    indexed = []
    for line in section.splitlines():
        if line.startswith("| ") and "`" in line:
            _, _, directory, names, _ = line.split("|")
            for name in re.findall(r"`([^`]+)`", names):
                indexed.append(Path("tools") / directory.strip(" `") / name)
    assert indexed and len(indexed) == len(set(indexed))
    checkout = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "tools"],
        cwd=REPO, text=True,
    )
    files = {Path(name) for name in checkout.split("\0") if name and (REPO / name).is_file()}
    assert files == set(indexed), "Update the active tools table with the live consumer of each file"
