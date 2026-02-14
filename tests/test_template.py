"""Tests for template rendering."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.template import render_prompt


def test_simple_variable():
    result = render_prompt("Hello {{ name }}!", {"name": "World"})
    assert result == "Hello World!"


def test_multiple_variables():
    result = render_prompt(
        "{{ greeting }}, {{ name }}!",
        {"greeting": "Hi", "name": "Alice"},
    )
    assert result == "Hi, Alice!"


def test_missing_variable():
    result = render_prompt("Hello {{ name }}!", {})
    assert result == "Hello !"


def test_no_variables():
    result = render_prompt("Static prompt", {})
    assert result == "Static prompt"


def test_complex_template():
    result = render_prompt(
        "Question: {{ question }}\nContext: {{ context }}",
        {"question": "What is ML?", "context": "Machine learning is..."},
    )
    assert "What is ML?" in result
    assert "Machine learning is..." in result


def test_special_characters():
    result = render_prompt(
        "Input: {{ input }}",
        {"input": '<script>alert("xss")</script>'},
    )
    assert '<script>alert("xss")</script>' in result
