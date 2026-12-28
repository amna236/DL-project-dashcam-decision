"""The interactive panels. Each one is an HTML/CSS/JS trio in app/ui, mounted with Streamlit components."""
from pathlib import Path

import streamlit as st

UI = Path(__file__).resolve().parent / "ui"


def _panel(name):
    text = lambda f: (UI / f).read_text(encoding="utf-8")
    return st.components.v2.component(name, html='<div class="wrap"></div>', css=text("shared.css") + text(f"{name}.css"),
                                      js=text("shared.js") + text(f"{name}.js"))


library, player, pipeline, results = (_panel(n) for n in ("library", "player", "pipeline", "results"))
