# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import sys
import textwrap
from pathlib import Path

import visionsim

# Sphinx loads extensions by module name and does not add the config directory to
# sys.path; _ext/ holds build-only extensions whose dependencies are in the docs group.
sys.path.insert(0, str(Path(__file__).resolve().parent / "_ext"))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "VisionSIM"
html_title = "VisionSIM"
copyright = "VisionSIM developers, 2026"
author = "Sacha Jungerman"
version = visionsim.__version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinxcontrib.programoutput",
    "sphinx_copybutton",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "click_extra.sphinx",
    "sphinxcontrib.video",
    "sphinx.ext.autosectionlabel",
    "sphinx_design",
    "sphinx_ext",
]
templates_path = ["_templates"]
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_static_path = ["_static"]
html_favicon = "_static/favicon.svg"
html_css_files = [
    "css/custom.css",
    "css/brand.css",
]
html_js_files = [
    "js/sync-videos.js",
    "js/node-graph.js",
]

html_theme_options = {
    "sidebar_hide_name": True,
    # Two wordmarks: the near-white one only reads on the dark ground.
    "light_logo": "logo-light.svg",
    "dark_logo": "logo.svg",
    # Furo writes these into its own `body`, `body[data-theme=dark]` and
    # prefers-dark rules, so the appearance toggle switches a whole palette
    # instead of fighting a single override on `body`.
    "light_css_variables": {
        "color-brand-primary": "#c02d0c",
        "color-brand-content": "#c02d0c",
        "color-brand-visited": "#8f2a10",
        "color-problematic": "#b30000",
        "color-foreground-primary": "#17191b",
        "color-foreground-secondary": "#4b5054",
        "color-foreground-muted": "#666b6e",
        "color-foreground-border": "#a29d94",
        "color-background-primary": "#fbfaf7",
        "color-background-secondary": "#f3f1ea",
        "color-background-hover": "#ece9e1",
        "color-background-hover--transparent": "#ece9e100",
        "color-background-border": "#e3ded4",
        "color-background-item": "#d9d3c8",
        "color-api-name": "#c02d0c",
        "color-api-pre-name": "#666b6e",
        "color-inline-code-background": "#f0eee7",
        "color-highlight-on-target": "#fff3cf",
        "color-guilabel-background": "#e9e5dc80",
        "color-guilabel-border": "#d5cfc480",
    },
    "dark_css_variables": {
        "color-brand-primary": "#ff7a5c",
        "color-brand-content": "#ff7a5c",
        "color-brand-visited": "#ffb38f",
        "color-problematic": "#ee5151",
        "color-foreground-primary": "#f3f3f0",
        "color-foreground-secondary": "#c2c5c2",
        "color-foreground-muted": "#8f938f",
        "color-foreground-border": "#2a2e31",
        "color-background-primary": "#0b0c0d",
        "color-background-secondary": "#0f1113",
        "color-background-hover": "#171a1c",
        "color-background-hover--transparent": "#171a1c00",
        "color-background-border": "#22262a",
        "color-background-item": "#141719",
        "color-admonition-background": "#121517",
        "color-api-name": "#ff7a5c",
        "color-api-pre-name": "#8f938f",
        "color-inline-code-background": "#15181a",
        "color-highlight-on-target": "#1b1f22",
        "color-guilabel-background": "#171a1d",
        "color-guilabel-border": "#2a2e31",
    },
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/WISION-Lab/visionsim",
            "html": textwrap.dedent(
                """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                  <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
                """
            ),
            "class": "",
        },
    ],
}

# -- Options for autodocs ----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html
autodoc_type_aliases = {"npt.ArrayLike": "npt.ArrayLike"}
autodoc_mock_imports = ["bpy", "visionsim.simulate.nodes"]
autodoc_default_options = {
    "special-members": "__init__,__call__",
}
autodoc_member_order = "bysource"

# -- Options for autosectionlabel---------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/autosectionlabel.html
autosectionlabel_prefix_document = True

# The changelog repeats the Keep a Changelog headings (Added/Changed/Fixed) under
# every release, which autosectionlabel reports as duplicate labels within the page.
suppress_warnings = ["autosectionlabel.changelog"]
