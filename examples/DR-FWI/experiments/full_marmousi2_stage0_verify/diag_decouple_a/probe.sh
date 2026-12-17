set -euo pipefail
source env.sh
echo $$ > logs/probe.pid
exec "$py" -B probe_a10_stage_a.py
