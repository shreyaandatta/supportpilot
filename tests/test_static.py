"""The pages must work under the Content-Security-Policy and never parse text as HTML."""

import re

from app.config import ROOT

STATIC = ROOT / "static"


def test_pages_keep_to_the_security_policy():
    for page in STATIC.glob("*.html"):
        text = page.read_text()
        assert not re.search(r"\sstyle=|<style|\son\w+=", text), page.name
        assert not re.search(r"<script(?![^>]*\ssrc=)", text), page.name
        # Links may leave the site. Nothing that loads may.
        assert not re.search(r"<(?!a\s)[^>]*\s(src|href)=\"(https?:|data:|//)", text), page.name


def test_scripts_and_styles_keep_to_the_security_policy():
    for script in STATIC.glob("js/*.js"):
        assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|eval\(", script.read_text())
    for sheet in STATIC.glob("css/*.css"):
        assert not re.search(r"data:|@import|url\(\s*[\"']?(https?:)?//", sheet.read_text())
