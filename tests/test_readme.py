"""Keep README.md, CAPABILITIES.md, and user guides synchronized with public surfaces."""

from __future__ import annotations

from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))

import check_docs


def test_quickstart_install_facades_and_vocabularies():
    errors = check_docs.check_quickstart_and_vocabularies(REPO)
    assert not errors, "\n  - ".join(errors)


def test_all_doc_links_anchors_and_examples_resolve():
    errors = check_docs.check_links_and_examples(REPO)
    assert not errors, "\n  - ".join(errors)
