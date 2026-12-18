#!/usr/bin/env bash
set -euo pipefail

# A full dependency resolution can upgrade OpenTelemetry past the version supported by Ray.
python3 -m pip install --no-deps multi-storage-client==1.6.0
python3 -m pip install 'xattr>=1.3,<2' 'wcmatch>=10,<11' 'tzdata>=2024.2,<2026' 'pyroute2>=0.9.4,<1'
python3 -c "import multistorageclient as msc; msc.torch.MultiStorageFileSystemReader"
