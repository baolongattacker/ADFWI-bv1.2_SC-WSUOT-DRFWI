set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=''
exec "$py" -B run_dual.py
