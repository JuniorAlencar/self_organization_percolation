#!/usr/bin/env bash
set -euo pipefail

# Protects SOP_data/published_dynamic and SOP_data/manifests_dynamic from deletion
# or renaming (even with `sudo rm -rf` or `mv`) by bind-mounting each directory
# onto itself. Inside the directories, writing, rewriting, overwriting, and SSH
# transfers (scp/rsync/sftp) continue to work normally.
#
# Note: `sudo rm -rf <dir>` cannot remove the protected directory itself
# ("Device or resource busy"), though it can still delete files inside it if
# run against the directory.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DIRS=(
    "${REPO_ROOT}/SOP_data/published_dynamic"
    "${REPO_ROOT}/SOP_data/manifests_dynamic"
)

FSTAB_TAG="# SOP_DYNAMIC_PROTECTION"

require_root() {
    if [[ "${EUID}" -ne 0 ]]; then
        echo "Error: this action requires root privileges. Run with: sudo $0 $*" >&2
        exit 1
    fi
}

usage() {
    cat <<EOF
Usage: $0 <command>

Commands:
  enable           Activate bind-mount protection now (requires sudo)
  disable          Remove bind-mount protection now (requires sudo)
  status           Show current protection status
  install-fstab    Enable protection now and persist across reboots in /etc/fstab (requires sudo)
  uninstall-fstab  Remove persistent /etc/fstab entries and disable protection (requires sudo)
EOF
}

cmd_status() {
    for dir in "${DIRS[@]}"; do
        if [[ ! -d "${dir}" ]]; then
            echo "[MISSING] ${dir}"
        elif mountpoint -q "${dir}"; then
            echo "[PROTECTED] ${dir} (active bind mount)"
        else
            echo "[UNPROTECTED] ${dir}"
        fi
    done
}

cmd_enable() {
    require_root enable
    for dir in "${DIRS[@]}"; do
        if [[ ! -d "${dir}" ]]; then
            echo "Error: directory does not exist: ${dir}" >&2
            exit 1
        fi
        if mountpoint -q "${dir}"; then
            echo "Already protected: ${dir}"
        else
            mount --bind "${dir}" "${dir}"
            echo "Protected: ${dir}"
        fi
    done
}

cmd_disable() {
    require_root disable
    for dir in "${DIRS[@]}"; do
        if mountpoint -q "${dir}"; then
            umount "${dir}"
            echo "Unprotected: ${dir}"
        else
            echo "Not protected: ${dir}"
        fi
    done
}

cmd_install_fstab() {
    require_root install-fstab
    local fstab="/etc/fstab"
    for dir in "${DIRS[@]}"; do
        if [[ ! -d "${dir}" ]]; then
            echo "Error: directory does not exist: ${dir}" >&2
            exit 1
        fi
        local entry="${dir} ${dir} none bind 0 0 ${FSTAB_TAG}"
        if grep -Fq "${dir} ${dir} none bind" "${fstab}"; then
            echo "fstab entry already exists for: ${dir}"
        else
            printf '%s\n' "${entry}" >> "${fstab}"
            echo "Added fstab entry for: ${dir}"
        fi
    done
    cmd_enable
}

cmd_uninstall_fstab() {
    require_root uninstall-fstab
    local fstab="/etc/fstab"
    if grep -Fq "${FSTAB_TAG}" "${fstab}"; then
        local tmp_fstab
        tmp_fstab="$(mktemp)"
        grep -Fv "${FSTAB_TAG}" "${fstab}" > "${tmp_fstab}"
        cat "${tmp_fstab}" > "${fstab}"
        rm -f "${tmp_fstab}"
        echo "Removed ${FSTAB_TAG} entries from ${fstab}"
    else
        echo "No ${FSTAB_TAG} entries found in ${fstab}"
    fi
    cmd_disable
}

case "${1:-}" in
    enable)
        cmd_enable
        ;;
    disable)
        cmd_disable
        ;;
    status)
        cmd_status
        ;;
    install-fstab)
        cmd_install_fstab
        ;;
    uninstall-fstab)
        cmd_uninstall_fstab
        ;;
    *)
        usage
        exit 1
        ;;
esac
