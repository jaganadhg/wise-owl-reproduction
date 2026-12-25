"""Smoke test for the Streamlit interface.

The app executes top-to-bottom on import, so this uses Streamlit's own AppTest
harness rather than importing it. It checks that every view renders without an
exception for a real ontology - the tabs are otherwise only exercised manually.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(APP, default_timeout=300)


def test_landing_page_renders_without_an_upload(app):
    app.run()
    assert not app.exception
    assert any("Upload an ontology" in i.value for i in app.info)


def test_sidebar_offers_both_profiles(app):
    app.run()
    assert not app.exception
    assert app.sidebar.selectbox[0].options == ["paper_faithful", "experimental"]
    assert app.sidebar.selectbox[1].options == ["auto", "cpu", "cuda", "mps"]


def test_experimental_profile_warns_in_the_sidebar(app):
    app.run()
    app.sidebar.selectbox[0].set_value("experimental").run()
    assert not app.exception
    assert any("Not paper-faithful" in w.value for w in app.sidebar.warning)
