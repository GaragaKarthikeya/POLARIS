#!/bin/bash
# Patch: comment out the incompatible line in DRAMPower Interface.h (idempotent)
INTERFACE_H="$(dirname "$0")/ext/DRAMPower/src/DRAMPower/DRAMPower/dram/Interface.h"
if [ ! -f "$INTERFACE_H" ]; then
    echo "[patch_drampower.sh] WARNING: $INTERFACE_H not found, skipping patch."
    exit 0
fi
if grep -qE '^[[:space:]]*TogglingHandleLastBurst\(\) = default;' "$INTERFACE_H"; then
    sed -i 's|^\([[:space:]]*\)TogglingHandleLastBurst() = default;|\1// TogglingHandleLastBurst() = default;  // patched by patch_drampower.sh|' "$INTERFACE_H"
    echo "[patch_drampower.sh] Patched: commented out TogglingHandleLastBurst() = default; in Interface.h"
else
    echo "[patch_drampower.sh] Already patched or line not found, skipping."
fi
