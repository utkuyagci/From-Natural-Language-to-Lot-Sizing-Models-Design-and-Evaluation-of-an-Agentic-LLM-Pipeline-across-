#!/bin/bash
# Run after any code changes to update the installed package.
# Non-editable install is required because Python 3.14 on macOS Sequoia
# sets UF_HIDDEN on pip-created .pth files, causing editable installs to break.
set -e
.venv/bin/pip install . --quiet
echo "Package installed. CLI ready: .venv/bin/lot-sizing-agent"
