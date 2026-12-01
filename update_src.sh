#!/usr/bin/env bash
set -uo pipefail

LOCAL_ROOT="$HOME/Documents/self_organization_percolation"
SRC_DIR="$LOCAL_ROOT/src/"
LOCAL_TESTS_DIR="$LOCAL_ROOT/SOP_data/tests_data/"

# Lista de transferências: "direcao|host|origem|destino"
TRANSFERS=(
    "up|gui|$SRC_DIR|/home/junioralencar/Documents/self_organization_percolation/src/"
    "up|lab|$SRC_DIR|/home/junior/Documents/self_organization_percolation/src/"
    "up|germano|$SRC_DIR|/home/junioralencar/Documents/self_organization_percolation/src/"
    "down|junioralencar@apolo|codes/SOP/SOP_data/tests_data/|$LOCAL_TESTS_DIR"
)

SOCKET_DIR="$(mktemp -d)"

cleanup() {
    for i in "${!TRANSFERS[@]}"; do
        IFS='|' read -r _ host _ _ <<< "${TRANSFERS[$i]}"
        local sock="$SOCKET_DIR/s$i.sock"
        if [[ -S "$sock" ]]; then
            ssh -S "$sock" -O exit "$host" >/dev/null 2>&1 || true
        fi
    done
    rm -rf "$SOCKET_DIR"
}
trap cleanup EXIT

echo "=== Autenticando nos servidores ==="
AUTH_OK=()
for i in "${!TRANSFERS[@]}"; do
    IFS='|' read -r _ host _ _ <<< "${TRANSFERS[$i]}"
    sock="$SOCKET_DIR/s$i.sock"
    echo "-> Conectando a $host..."
    if ssh -MNf -o ControlMaster=yes -o ControlPersist=10m -o ConnectTimeout=10 -S "$sock" "$host" && [[ -S "$sock" ]]; then
        AUTH_OK[$i]=1
    else
        echo "   [ERRO] Falha ao autenticar em $host."
        AUTH_OK[$i]=0
    fi
done

mkdir -p "$LOCAL_TESTS_DIR"

echo ""
echo "=== Iniciando transferências em paralelo ==="
PIDS=()
for i in "${!TRANSFERS[@]}"; do
    if [[ "${AUTH_OK[$i]}" -ne 1 ]]; then
        PIDS[$i]=""
        continue
    fi

    IFS='|' read -r dir host src dst <<< "${TRANSFERS[$i]}"
    sock="$SOCKET_DIR/s$i.sock"

    (
        ssh_cmd="ssh -S $sock -o BatchMode=yes"
        if [[ "$dir" == "up" ]]; then
            rsync -avzc --partial --stats -e "$ssh_cmd" "$src" "$host:$dst" 2>&1 \
                | awk -v p="[$host]" '{print p, $0; fflush()}'
        else
            rsync -avz --partial --stats -e "$ssh_cmd" "$host:$src" "$dst" 2>&1 \
                | awk -v p="[$host]" '{print p, $0; fflush()}'
        fi
        exit "${PIPESTATUS[0]}"
    ) &
    PIDS[$i]=$!
done

echo ""
EXIT_CODE=0
for i in "${!TRANSFERS[@]}"; do
    IFS='|' read -r dir host _ _ <<< "${TRANSFERS[$i]}"
    pid="${PIDS[$i]}"

    if [[ -z "$pid" ]]; then
        echo "[FALHA] $host ($dir): não autenticado"
        EXIT_CODE=1
        continue
    fi

    if wait "$pid"; then
        echo "[OK]    $host ($dir)"
    else
        echo "[FALHA] $host ($dir)"
        EXIT_CODE=1
    fi
done

exit "$EXIT_CODE"
