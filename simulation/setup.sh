#!/usr/bin/env bash
# Install POLARIS into a checkout of COSM's public artifact (doi:10.5281/zenodo.19660293) and build the simulator.
# usage: COSM_ROOT=/path/to/cosm-artifact bash simulation/setup.sh [make-jobs]
set -euo pipefail
: "${COSM_ROOT:?set COSM_ROOT to the directory of the COSM artifact}"
HERE=$(cd "$(dirname "$0")/.." && pwd)
SIM="$COSM_ROOT/simulations/simulator"
# 1) POLARIS driver: a copy of COSM's Simulator.py with harness/simulator_polaris.patch (one decision per PIM kernel)
cp "$SIM/Simulator.py" "$SIM/Simulator_polaris.py"
patch --quiet "$SIM/Simulator_polaris.py" < "$HERE/harness/simulator_polaris.patch"
cp "$HERE/polaris/polaris_agent.py" "$SIM/polaris_agent.py"
# 2) simulator extensions for the 2-core, online-sensing and window-noise runs (harness/ramulator2_polaris.patch);
#    all are off by default, so the sweep and live runs see COSM's simulator unchanged
patch --quiet -d "$COSM_ROOT" -p1 < "$HERE/harness/ramulator2_polaris.patch"
# 3) rotated copies of the CPU traces (each run can start the CPU trace at a different point)
python3 "$HERE/simulation/make_rotations.py"
# 4) build
cd "$COSM_ROOT" && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
make -j"${1:-8}"
echo "POLARIS installed into $COSM_ROOT"
