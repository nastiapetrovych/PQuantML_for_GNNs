REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
SCRIPTS=$REPO/scripts
DATA_DIR=${DATA_DIR:-/eos/home-a/apetrovy/PQuant/datasets}
LOG_DIR=${LOG_DIR:-$REPO/logs}
PYENV=${PYENV:-}
TRT_DIR=${TRT_DIR:-}
