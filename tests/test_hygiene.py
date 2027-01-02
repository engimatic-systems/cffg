"""Repo hygiene: modular documentation layout, budgets, and todo-note discipline."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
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


# An edge points from an importer to a package it may depend on.
_DEPENDENCIES = {
    "core": set(),
    "kernels": {"core"},
    "compiler": {"core", "kernels"},
    "vm": {"core", "kernels", "compiler"},
    "goals": {"core", "kernels"},
    "models": {"core", "kernels", "compiler", "vm"},
    "agents": {"core", "kernels", "compiler", "vm", "models", "goals"},
    "viz": {"core", "compiler", "vm"},
    "studio": {"core", "kernels", "compiler", "vm", "models", "goals", "agents", "viz"},
}


def _imports(tree, package):
    """Include deferred, type-only, relative and literal dynamic imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                yield node.lineno, item.name
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                yield node.lineno, f"{base}.{item.name}"
        elif isinstance(node, ast.Call):
            call = node.func
            name = call.attr if isinstance(call, ast.Attribute) else getattr(call, "id", "")
            if name in {"__import__", "import_module"} and node.args:
                value = node.args[0]
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    yield node.lineno, resolve_name(value.value, package)


def _layer_violations(relative, source, exports):
    owner = relative.parts[0]
    package = ".".join(("cffg", *relative.parent.parts))
    for line, name in _imports(ast.parse(source), package):
        top, _, rest = name.partition(".")
        if owner == "core" and top in {"jax", "jaxlib", "equinox"}:
            yield line, name
        if top != "cffg":
            continue
        target = rest.partition(".")[0]
        if owner == "studio" and target != owner:
            if rest in exports:
                continue
            if any(part.startswith("_") or part == "*" for part in rest.split(".")):
                yield line, name
                continue
        if target != owner and target not in _DEPENDENCIES[owner]:
            yield line, name
        if owner == "goals" and target == "kernels" and rest not in {
            "kernels.registry.kernel_for", "kernels.registry.BUILTIN_KERNELS",
        }:
            yield line, name


def test_library_imports_follow_the_layer_dependencies():
    from graphlib import TopologicalSorter
    import cffg

    tuple(TopologicalSorter(_DEPENDENCIES).static_order())
    root = REPO / "src/cffg"
    assert {p.name for p in root.glob("*.py")} == {"__init__.py"}
    assert {p.parent.name for p in root.glob("*/__init__.py")} == set(_DEPENDENCIES)
    violations = []
    for path in root.glob("*/**/*.py"):
        relative = path.relative_to(root)
        for line, name in _layer_violations(relative, path.read_text(), cffg.__all__):
            violations.append(f"{relative}:{line} imports {name}")
    assert not violations, "\n".join(violations)


def test_layer_check_resolves_indirect_dependencies():
    def violations(path, source):
        return [name for _, name in _layer_violations(Path(path), source, {"Engine"})]

    assert violations("core/example.py", "def late():\n    from .. import vm") == ["cffg.vm"]
    assert violations("vm/op.py", "import cffg.studio.cli") == ["cffg.studio.cli"]
    assert violations("kernels/op.py", 'import_module("cffg.compiler")') == ["cffg.compiler"]
    assert violations("studio/ui.py", "from cffg.vm import _secret") == ["cffg.vm._secret"]
    assert not violations("studio/ui.py", "from cffg import Engine")


def test_model_authoring_and_rendering_start_without_jax():
    subprocess.run([sys.executable, "-c", """
import sys
import cffg
import cffg.core
import cffg.goals
import cffg.viz
assert not {"jax", "jaxlib", "equinox"} & sys.modules.keys()
"""], check=True)


def test_readme_entry_points_distinguish_types_imports_and_keywords():
    readme = (REPO / "README.md").read_text()
    assert check_docs.check_entry_points(readme) == []
    for valid, invalid in [
        ("cffg.models.lgssm", "lgssm"),
        ("cffg.Engine.plan", "cffg.Engine.missing"),
        ('"gaussian_affine"', '"not_a_factor"'),
        ('"gaussian_affine"', "gaussian_affine"),
        ('semiring="max"', 'semiring="bogus"'),
    ]:
        errors = check_docs.check_entry_points(readme.replace(valid, invalid))
        assert any(invalid in error for error in errors)


def test_goal_facade_inventory_and_count_are_checked(tmp_path):
    (tmp_path / "README.md").write_text((REPO / "README.md").read_text())
    (tmp_path / "docs").mkdir()
    cap = (REPO / "docs/CAPABILITIES.md").read_text()
    text = cap.replace("goal authoring and lowering (9)", "goal authoring and lowering (8)")
    text = text.replace("`CategoricalRule`, `NumericRule`", "`NumericRule`")
    (tmp_path / "docs/CAPABILITIES.md").write_text(text)
    errors = check_docs.check_quickstart_and_vocabularies(tmp_path)
    assert any("facade-goals mismatch" in error for error in errors)
    assert any("cffg.goals" in error and "count" in error for error in errors)


def test_composability_matrix_and_table_cell_word_budgets(tmp_path):
    assert not check_docs.check_composability_and_cell_budgets(REPO)

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    ok_24 = " ".join(f"word{i}" for i in range(24))
    long_25 = " ".join(f"word{i}" for i in range(25))
    long_19 = " ".join(f"word{i}" for i in range(19))
    long_13 = " ".join(f"m{i}" for i in range(13))
    # Outer-pipe-free rows, escaped pipes, bare URLs, empty-target ≈ link, >12 words in col 1 & col 3.
    (docs_dir / "LIMITATIONS.md").write_text(
        "# Limitations\n\n## 1. Composability Matrix\n\nLegend: ✅ ≈ 🚧 ❌\n\n"
        "Family | AxisA | AxisB\n---|---|---\n"
        f"{long_13} | ≈ [empty]() | {long_13}\n\n"
        "## 3. Practical Limitations and Workarounds\n\n"
        "ID | Try | Happens | Workaround\n---|---|---|---\n"
        rf"**L0** | a \| b | {long_25} https://example.com/bare/url/ignored | {ok_24} [link](https://example.com/a/b)" + "\n"
        f"**L1** | ok | ok | {long_25} [link](https://example.com/very/long/url)\n"
    )
    (docs_dir / "CAPABILITIES.md").write_text(
        "# Capabilities\n\n## 1. Support Across Runtime Surfaces\n\n"
        "Domain | E | R | L | G | C | S | Sem\n---|---|---|---|---|---|---|---\n"
        f"**Test** | ✅ {long_19} | ✅ | ✅ | ✅ | ✅ | ✅ | {long_25} word25\n"
    )
    errors = check_docs.check_composability_and_cell_budgets(tmp_path)
    assert any("Legend missing glyph" in e and "❓" in e for e in errors)
    assert any("No transitive" in e for e in errors)
    assert any("approximate cell" in e for e in errors)
    assert any("LIMITATIONS.md §1" in e and "col 1" in e and "13 visible words" in e for e in errors)
    assert any("LIMITATIONS.md §1" in e and "col 3" in e and "13 visible words" in e for e in errors)
    assert not any("**L0**" in e for e in errors)
    assert any("**L1**" in e and "26 visible words" in e for e in errors)
    assert any("CAPABILITIES.md §1" in e and "19 visible words" in e for e in errors)

    # Wholly fenced Legend, missing CAPABILITIES §1, and empty §3 table must fail loudly.
    (docs_dir / "LIMITATIONS.md").write_text(
        "# Limitations\n\n## 1. Composability Matrix\n\n"
        "```\nLegend: ✅ ≈ 🚧 ❌ ❓\nNo transitive claims.\n```\n\n"
        "| F | A |\n|---|---|\n| X | ✅ |\n\n"
        "## 3. Practical Limitations and Workarounds\n\n| ID | Try |\n|---|---|\n"
    )
    (docs_dir / "CAPABILITIES.md").write_text("# Capabilities\n\n## 2. Factors\n")
    missing_errors = check_docs.check_composability_and_cell_budgets(tmp_path)
    assert any("missing 'Legend:' line" in e for e in missing_errors)
    assert any("No transitive" in e for e in missing_errors)
    assert any("§3 Practical Limitations and Workarounds has no data rows" in e for e in missing_errors)
    assert any("missing '## 1. Support Across Runtime Surfaces'" in e for e in missing_errors)


def test_new_ticket_why_template_lint(tmp_path):
    assert not check_docs.check_new_ticket_why_template(REPO)

    tdir = tmp_path / ".tickets"
    tdir.mkdir()
    (tdir / "cff-new1.md").write_text(
        "---\nid: cff-new1\nstatus: open\ncreated: 2027-01-01T12:00:00Z\n---\n"
        "# Good new ticket (plain, backticked, and wrapped bullets)\n\n## Why / Capability\n\n"
        "- **User story:**\n  Rover + industrial pump on next line.\n"
        "- **`Approach & North Star`:** Composable factor.\n"
        "- **Before vs. after:** Replaces loop.\n"
        "- **`Not included yet`:** None (within H1–H9).\n"
    )
    (tdir / "cff-new2.md").write_text(
        "---\nid: cff-new2\nstatus: open\ncreated: 2027-01-02T00:00:00Z\n---\n"
        "# Bad new ticket (fenced fake labels + empty bullet)\n\n## Why / Capability\n\n"
        "- **User story:**   \n"
        "```markdown\n- **Approach & North Star:** Inside fence.\n"
        "- **Before vs. after:** Inside fence.\n- **Not included yet:** Inside fence.\n```\n"
    )
    (tdir / "cff-new3.md").write_text(
        "---\nid: cff-new3\nstatus: open\ncreated: 2027-01-02T00:00:00Z\n---\n"
        "# Bad new ticket (wholly fenced Why heading)\n\n"
        "```markdown\n## Why / Capability\n- **User story:** Fake.\n```\n"
    )
    (tdir / "cff-new4.md").write_text(
        "---\nid: cff-new4\nstatus: open\ncreated: 2027-01-02T00:00:00Z\n---\n"
        "# Bad new ticket (empty bullets before sibling list items or headings)\n\n## Why / Capability\n\n"
        "- **User story:**\n+ Other item.\n"
        "- **Approach & North Star:**\n1. Ordered item.\n"
        "- **Before vs. after:**\n### Subheading\n"
        "- **Not included yet:**\n2) Paren ordered item.\n"
    )
    (tdir / "cff-old1.md").write_text(
        "---\nid: cff-old1\nstatus: open\ncreated: 2026-12-31T23:59:59Z\n---\n"
        "# Pre-2027 open ticket exempt\n\n## Why / Capability\n\nLegacy prose.\n"
    )
    (tdir / "cff-cls1.md").write_text(
        "---\nid: cff-cls1\nstatus: closed\ncreated: 2027-01-02T00:00:00Z\n---\n"
        "# Closed 2027 ticket exempt\n\n## Why / Capability\n\nDone.\n"
    )
    errors = check_docs.check_new_ticket_why_template(tmp_path)
    assert len([e for e in errors if "cff-new2.md" in e]) == 4
    assert any("cff-new3.md" in e and "missing '## Why / Capability'" in e for e in errors)
    assert len([e for e in errors if "cff-new4.md" in e]) == 4
    assert not any("cff-new1.md" in e or "cff-old1.md" in e or "cff-cls1.md" in e for e in errors)
