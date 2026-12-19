set -euo pipefail
python -u resume_expansion.py
python -u expanded.py test
echo EXPANDED_COMPLETE
