"""Tests to verify Phase 1.1 visualization module setup."""

from pathlib import Path

import pytest

JS_ROOT = Path("cogniarch/visualization/static/js")
TEMPLATES_ROOT = Path("cogniarch/visualization/templates")

EXPECTED_JS_FILES = [
    "app.js",
    "core/colors.js",
    "core/config.js",
    "core/data-source.js",
    "core/event-bus.js",
    "core/network-graph.js",
    "core/spatial-index.js",
    "core/temporal-buffer.js",
    "core/time-series-store.js",
    "lenses/lens-base.js",
    "lenses/physical-lens.js",
    "panels/inspector-panel.js",
    "panels/side-panel-manager.js",
    "panels/timeline-panel.js",
    "renderers/agent-renderer.js",
    "renderers/canvas-compositor.js",
    "renderers/grid-renderer.js",
    "renderers/overlay-renderer.js",
    "utils/export.js",
]

EXPECTED_TEMPLATES = [
    "live_new.html",
    "dashboard_new.html",
]


class TestJSModules:
    """Verify all JavaScript modules exist on disk."""

    def test_js_root_exists(self):
        assert JS_ROOT.is_dir(), f"JS root directory missing: {JS_ROOT}"

    @pytest.mark.parametrize("js_file", EXPECTED_JS_FILES)
    def test_js_module_exists(self, js_file: str):
        path = JS_ROOT / js_file
        assert path.exists(), f"Missing JS module: {path}"

    def test_all_js_modules_count(self):
        """Verify no expected files are missing (bulk check)."""
        missing = [f for f in EXPECTED_JS_FILES if not (JS_ROOT / f).exists()]
        assert not missing, f"Missing {len(missing)} JS modules: {missing}"


class TestTemplates:
    """Verify visualization templates exist on disk."""

    def test_templates_dir_exists(self):
        assert TEMPLATES_ROOT.is_dir(), f"Templates directory missing: {TEMPLATES_ROOT}"

    @pytest.mark.parametrize("template", EXPECTED_TEMPLATES)
    def test_template_exists(self, template: str):
        path = TEMPLATES_ROOT / template
        assert path.exists(), f"Missing template: {path}"

    def test_all_templates_count(self):
        """Verify no expected templates are missing (bulk check)."""
        missing = [t for t in EXPECTED_TEMPLATES if not (TEMPLATES_ROOT / t).exists()]
        assert not missing, f"Missing {len(missing)} templates: {missing}"


class TestPythonImports:
    """Verify Python visualization modules import without errors."""

    def test_dashboard_module_imports(self):
        import cogniarch.visualization.dashboard  # noqa: F401

    def test_server_module_imports(self):
        import cogniarch.visualization.server  # noqa: F401
