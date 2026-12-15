#!/usr/bin/env bash
# ============================================================================
# patches/01_setup_grayskull_hugepages.sh
# Fixes the UMD warning on dual-card Grayskull hosts:
#   "NumHostMemChannels: 1 used for device_id: 0xfaca less than target: 2."
#
# Root Cause (verified on spinoza, 64 GB DDR5):
#   /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages was set to 2,
#   giving only 1 GiB per card across 2 Grayskull cards (1 host channel each).
#   Provisioning 4 x 1 GiB hugepages (4 GiB total) gives BOTH e150 and e75
#   their full 2 host DMA channels (2 GiB per card).
#
# Usage: sudo bash patches/01_setup_grayskull_hugepages.sh [--persist]
# ============================================================================
set -euo pipefail

TARGET_1G_PAGES="${TARGET_1G_PAGES:-4}"
PERSIST=0
if [[ "${1:-}" == "--persist" ]]; then
    PERSIST=1
fi

echo "=== Current HugePage Allocation ==="
echo "  1 GiB pages: $(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null || echo 0)"
echo "  2 MiB pages: $(cat /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages 2>/dev/null || echo 0)"

if [[ $EUID -ne 0 ]]; then
    echo "[ERROR] Run with sudo to update /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"
    exit 1
fi

echo "=== Allocating ${TARGET_1G_PAGES} x 1 GiB HugePages (2 channels x 2 Grayskull cards) ==="
echo "${TARGET_1G_PAGES}" > /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
ACTUAL=$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages)
echo "  Allocated 1 GiB HugePages: ${ACTUAL} / ${TARGET_1G_PAGES}"

if [[ "${ACTUAL}" -lt "${TARGET_1G_PAGES}" ]]; then
    echo "  [NOTE] Runtime 1 GiB hugepage allocation fragmented; add kernel boot args:"
    echo "         default_hugepagesz=1G hugepagesz=1G hugepages=${TARGET_1G_PAGES} pcie_aspm=off"
fi

if [[ "${PERSIST}" -eq 1 ]]; then
    cat <<EOF > /etc/sysctl.d/99-tenstorrent-grayskull.conf
# Dual Grayskull (e150 + e75) host DMA & hugepage tuning
vm.nr_hugepages = 2048
EOF
    echo "  Wrote /etc/sysctl.d/99-tenstorrent-grayskull.conf"
    echo "  For 1 GiB pages across reboots, add to GRUB_CMDLINE_LINUX_DEFAULT:"
    echo "    hugepagesz=1G hugepages=${TARGET_1G_PAGES} pcie_aspm=off"
fi
