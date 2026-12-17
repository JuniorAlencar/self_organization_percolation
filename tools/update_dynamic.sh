#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_SOP_ROOT="${SCRIPT_DIR}/../SOP_data"
SOP_ROOT="${SOP_ROOT:-$DEFAULT_SOP_ROOT}"
PUBLISHED_DIR="${PUBLISHED_DIR:-published_dynamic}"
MANIFESTS_DIR="${MANIFESTS_DIR:-manifests_dynamic}"
if [[ -z "${DYNAMIC_JOBS:-}" ]]; then
  DETECTED_CORES="$(nproc 2>/dev/null || echo 4)"
  if (( DETECTED_CORES > 5 )); then
    DYNAMIC_JOBS=10
  elif (( DETECTED_CORES > 1 )); then
    DYNAMIC_JOBS=$((DETECTED_CORES - 1))
  else
    DYNAMIC_JOBS=1
  fi
fi

DYNAMIC_RAW_DIRS="${DYNAMIC_RAW_DIRS:-tests_data}"
DYNAMIC_FINGERPRINT_MODE="${DYNAMIC_FINGERPRINT_MODE:-stat}"
DYNAMIC_DETECT_REPLACED_FILES="${DYNAMIC_DETECT_REPLACED_FILES:-0}"
# Keep averaged pt/ft time series in published bundles by default. The lighter
# profiles/scalars modes remain available through DYNAMIC_SERIES_MODE.
DYNAMIC_SERIES_MODE="${DYNAMIC_SERIES_MODE:-full}"
DYNAMIC_WRITE_ALL_DATA="${DYNAMIC_WRITE_ALL_DATA:-1}"
DYNAMIC_REBUILD_ALL_DATA="${DYNAMIC_REBUILD_ALL_DATA:-1}"
DYNAMIC_MIGRATE_PUBLISHED="${DYNAMIC_MIGRATE_PUBLISHED:-0}"
DYNAMIC_MIGRATE_CONTROL_RULES="${DYNAMIC_MIGRATE_CONTROL_RULES:-1}"
DYNAMIC_MIGRATE_TMAX="${DYNAMIC_MIGRATE_TMAX:-1}"

SKIP_DYNAMIC="${DYNAMIC_SKIP_DYNAMIC_GROWTH:-${SKIP_DYNAMIC:-0}}"
SKIP_HEIGHT_SAMPLES="${DYNAMIC_SKIP_HEIGHT_SAMPLES:-${SKIP_HEIGHT_SAMPLES:-0}}"
SKIP_HEIGHT_ENSEMBLE="${DYNAMIC_SKIP_HEIGHT_ENSEMBLE:-${SKIP_HEIGHT_ENSEMBLE:-0}}"
# By default, process only dynamic JSON samples used to generate the .dat files.
# Height processing (.yts) can be enabled explicitly with --with-height.
SKIP_HEIGHT="${DYNAMIC_SKIP_HEIGHT_SERIES:-${SKIP_HEIGHT:-1}}"
HEIGHT_MIN_COUNT="${HEIGHT_MIN_COUNT:-1}"
HEIGHT_MAX_SAMPLES="${HEIGHT_MAX_SAMPLES:-}"
HEIGHT_FORCE_REFRESH="${HEIGHT_FORCE_REFRESH:-0}"

PASSTHROUGH_ARGS=()
RAW_DIRS_SPECIFIED=0
USER_RAW_DIRS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -j|--jobs)
      (($# >= 2)) || { echo "[ERROR] --jobs requires a value" >&2; exit 2; }
      DYNAMIC_JOBS="$2"
      shift 2
      ;;
    --raw-dir)
      RAW_DIRS_SPECIFIED=1
      USER_RAW_DIRS+=("$2")
      shift 2
      ;;
    --raw-dirs)
      RAW_DIRS_SPECIFIED=1
      shift
      while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
        USER_RAW_DIRS+=("$1")
        shift
      done
      ;;
    --skip-dynamic)
      SKIP_DYNAMIC=1
      shift
      ;;
    --skip-height)
      SKIP_HEIGHT=1
      shift
      ;;
    --with-height)
      SKIP_HEIGHT=0
      shift
      ;;
    --skip-height-samples)
      SKIP_HEIGHT_SAMPLES=1
      shift
      ;;
    --skip-height-ensemble)
      SKIP_HEIGHT_ENSEMBLE=1
      shift
      ;;
    --only-dynamic)
      SKIP_DYNAMIC=0
      SKIP_HEIGHT=1
      shift
      ;;
    --only-height)
      SKIP_DYNAMIC=1
      SKIP_HEIGHT=0
      shift
      ;;
    --rebuild-all-data)
      DYNAMIC_REBUILD_ALL_DATA=1
      shift
      ;;
    --no-rebuild-all-data|--incremental)
      DYNAMIC_REBUILD_ALL_DATA=0
      shift
      ;;
    --height-min-count)
      HEIGHT_MIN_COUNT="$2"
      shift 2
      ;;
    --height-max-samples)
      HEIGHT_MAX_SAMPLES="$2"
      shift 2
      ;;
    --refresh-height)
      HEIGHT_FORCE_REFRESH=1
      shift
      ;;
    --sop-root)
      (($# >= 2)) || { echo "[ERROR] --sop-root requires a value" >&2; exit 2; }
      SOP_ROOT="$2"
      shift 2
      ;;
    --published-dir)
      (($# >= 2)) || { echo "[ERROR] --published-dir requires a value" >&2; exit 2; }
      PUBLISHED_DIR="$2"
      shift 2
      ;;
    --manifests-dir)
      (($# >= 2)) || { echo "[ERROR] --manifests-dir requires a value" >&2; exit 2; }
      MANIFESTS_DIR="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [options] [process_dynamic_growth options]"
      echo ""
      echo "Processes dynamic JSON time series and generates .dat files by default:"
      echo "  1) process_dynamic_growth.py          (raw JSON -> published, manifests & .dat)"
      echo "Optional height stages (enable with --with-height):"
      echo "  2) process_height_timeseries.py       (.yts -> height sample measures)"
      echo "  3) process_height_ensemble_series.py  (.yts -> height ensemble timeseries)"
      echo ""
      echo "Pipeline control:"
      echo "  --sop-root PATH         SOP data root directory (default: SOP_data)"
      echo "  --published-dir DIR     Published output folder relative to sop-root (default: published_dynamic)"
      echo "  --manifests-dir DIR     Manifests directory relative to sop-root (default: manifests_dynamic)"
      echo "  --raw-dir DIR           Raw data directory (default: tests_data)"
      echo "  --raw-dirs DIRS...      One or more raw data directories"
      echo "  -j, --jobs N            Number of worker processes for dynamic processing (default: auto, up to 10)"
      echo "  --rebuild-all-data      Force rebuilding all_data/all_colors from published bundles (default)"
      echo "  --no-rebuild-all-data   Use incremental .dat updates instead of rebuilding from all published bundles"
      echo "  --skip-dynamic          Skip dynamic growth JSON processing"
      echo "  --skip-height           Skip both height timeseries steps (default)"
      echo "  --with-height           Enable height processing alongside dynamic JSON"
      echo "  --skip-height-samples   Skip individual .yts sample measurements"
      echo "  --skip-height-ensemble  Skip .yts ensemble series averaging"
      echo "  --only-dynamic          Run only dynamic growth JSON processing"
      echo "  --only-height           Run only height processing"
      echo "  --height-min-count N    Min sample count threshold for ensemble (default: 1)"
      echo "  --height-max-samples N  Cap samples processed per parameter group"
      echo "  --refresh-height        Force scanning/rebuilding height outputs"
      echo "  --delete-processed-raw-json"
      echo "                         Delete processed raw .json samples after publishing; keeps .yts files"
      echo ""
      echo "All other options are forwarded directly to process_dynamic_growth.py."
      exit 0
      ;;
    *)
      PASSTHROUGH_ARGS+=("$1")
      shift
      ;;
  esac
done

[[ "${DYNAMIC_JOBS}" =~ ^[1-9][0-9]*$ ]] || {
  echo "[ERROR] jobs must be a positive integer" >&2; exit 2;
}

if [[ "${SOP_ROOT}" = /* ]]; then
  SOP_ROOT="$(cd "${SOP_ROOT}" 2>/dev/null && pwd || echo "${SOP_ROOT}")"
else
  SOP_ROOT="$(cd "${SOP_ROOT}" 2>/dev/null && pwd || realpath "${SOP_ROOT}" 2>/dev/null || echo "${SOP_ROOT}")"
fi

case "$(basename "${SOP_ROOT}")" in
  published_dynamic|published_counts|raw_fractions|raw_growth_test_dynamic|tests_data|processed_height_timeseries)
    echo "[ERROR] SOP_ROOT cannot be a subdirectory of SOP_data (${SOP_ROOT}). It must point to SOP_data." >&2
    exit 1
    ;;
esac

if (( RAW_DIRS_SPECIFIED > 0 )); then
  RAW_DIRS_ARRAY=()
  for entry in "${USER_RAW_DIRS[@]}"; do
    for sub in $entry; do
      RAW_DIRS_ARRAY+=("$sub")
    done
  done
else
  RAW_DIRS_ARRAY=()
  for sub in $DYNAMIC_RAW_DIRS; do
    RAW_DIRS_ARRAY+=("$sub")
  done
fi

if [[ "${SKIP_HEIGHT}" == "1" || "${SKIP_HEIGHT}" == "true" ]]; then
  SKIP_HEIGHT_SAMPLES=1
  SKIP_HEIGHT_ENSEMBLE=1
fi

mkdir -p \
  "${SOP_ROOT}/raw_growth_test_dynamic" \
  "${SOP_ROOT}/tests_data" \
  "${SOP_ROOT}/${PUBLISHED_DIR}" \
  "${SOP_ROOT}/${MANIFESTS_DIR}" \
  "${SOP_ROOT}/processed_height_timeseries" \
  "${SOP_ROOT}/logs" \
  "${SOP_ROOT}/tmp"

# Safety guard: ensure no empty nested published directory exists
if [[ -d "${SOP_ROOT}/${PUBLISHED_DIR}/${PUBLISHED_DIR}" ]]; then
  rmdir "${SOP_ROOT}/${PUBLISHED_DIR}/${PUBLISHED_DIR}" 2>/dev/null || true
fi

EXTRA_ARGS=(
  --raw-dirs "${RAW_DIRS_ARRAY[@]}"
  --fingerprint-mode "${DYNAMIC_FINGERPRINT_MODE}"
  --series-mode "${DYNAMIC_SERIES_MODE}"
)

if [[ -n "${DYNAMIC_JOBS}" ]]; then
  EXTRA_ARGS+=(-j "${DYNAMIC_JOBS}")
fi

if [[ "${DYNAMIC_DETECT_REPLACED_FILES}" == "0" || "${DYNAMIC_DETECT_REPLACED_FILES}" == "false" ]]; then
  EXTRA_ARGS+=(--no-detect-replaced-files)
else
  EXTRA_ARGS+=(--detect-replaced-files)
fi

if [[ "${DYNAMIC_WRITE_ALL_DATA}" == "0" || "${DYNAMIC_WRITE_ALL_DATA}" == "false" ]]; then
  EXTRA_ARGS+=(--skip-all-data)
else
  EXTRA_ARGS+=(--write-all-data)
fi

if [[ "${DYNAMIC_REBUILD_ALL_DATA}" == "1" || "${DYNAMIC_REBUILD_ALL_DATA}" == "true" ]]; then
  EXTRA_ARGS+=(--rebuild-all-data)
fi

if [[ "${DYNAMIC_MIGRATE_PUBLISHED}" == "0" || "${DYNAMIC_MIGRATE_PUBLISHED}" == "false" ]]; then
  EXTRA_ARGS+=(--no-migrate-published)
else
  EXTRA_ARGS+=(--migrate-published)
fi

if [[ "${DYNAMIC_MIGRATE_CONTROL_RULES}" == "0" || "${DYNAMIC_MIGRATE_CONTROL_RULES}" == "false" ]]; then
  EXTRA_ARGS+=(--no-migrate-control-rules --rebuild-all-data)
else
  EXTRA_ARGS+=(--migrate-control-rules)
fi

if [[ "${DYNAMIC_MIGRATE_TMAX}" == "0" || "${DYNAMIC_MIGRATE_TMAX}" == "false" ]]; then
  EXTRA_ARGS+=(--no-migrate-tmax --rebuild-all-data)
else
  EXTRA_ARGS+=(--migrate-tmax)
fi

echo "[update_dynamic] SOP_ROOT=${SOP_ROOT}"
echo "[update_dynamic] Config: raw_dirs=${RAW_DIRS_ARRAY[*]} jobs=${DYNAMIC_JOBS} series_mode=${DYNAMIC_SERIES_MODE} all_data=${DYNAMIC_WRITE_ALL_DATA} migrate=${DYNAMIC_MIGRATE_PUBLISHED} migrate_control_rules=${DYNAMIC_MIGRATE_CONTROL_RULES} migrate_tmax=${DYNAMIC_MIGRATE_TMAX}"
echo "[update_dynamic] Stages: dynamic_growth=$(( 1 - SKIP_DYNAMIC )) height_samples=$(( 1 - SKIP_HEIGHT_SAMPLES )) height_ensemble=$(( 1 - SKIP_HEIGHT_ENSEMBLE ))"

HEIGHT_DIRTY_MARKER="${SOP_ROOT}/.height_yts_dirty"
HEIGHT_COMPLETE_MARKER="${SOP_ROOT}/processed_height_timeseries/.height_pipeline_complete"
HEIGHT_CONFIG="version=1;raw_dirs=${RAW_DIRS_ARRAY[*]};min_count=${HEIGHT_MIN_COUNT};max_samples=${HEIGHT_MAX_SAMPLES}"
HEIGHT_AGGREGATES_EXIST=0
if [[ -f "${SOP_ROOT}/processed_height_timeseries/height_sample_measures_all.csv.gz" \
   && -f "${SOP_ROOT}/processed_height_timeseries/height_group_summary.csv.gz" \
   && -f "${SOP_ROOT}/processed_height_timeseries/height_ensemble_timeseries_all.csv.gz" ]]; then
  HEIGHT_AGGREGATES_EXIST=1
fi

if [[ "${SKIP_HEIGHT_SAMPLES}" == "0" && "${SKIP_HEIGHT_ENSEMBLE}" == "0" \
   && "${HEIGHT_FORCE_REFRESH}" != "1" && "${HEIGHT_FORCE_REFRESH}" != "true" \
   && "${HEIGHT_AGGREGATES_EXIST}" == "1" ]]; then
  HEIGHT_IS_CURRENT=0
  if [[ -f "${HEIGHT_COMPLETE_MARKER}" \
     && "$(cat "${HEIGHT_COMPLETE_MARKER}")" == "${HEIGHT_CONFIG}" \
     && ( ! -f "${HEIGHT_DIRTY_MARKER}" || ! "${HEIGHT_DIRTY_MARKER}" -nt "${HEIGHT_COMPLETE_MARKER}" ) ]]; then
    HEIGHT_IS_CURRENT=1
  elif [[ ! -f "${HEIGHT_COMPLETE_MARKER}" && ! -f "${HEIGHT_DIRTY_MARKER}" ]]; then
    printf '%s\n' "${HEIGHT_CONFIG}" > "${HEIGHT_COMPLETE_MARKER}"
    HEIGHT_IS_CURRENT=1
    echo "[update_dynamic] Adopted existing height aggregates as current."
  fi

  if [[ "${HEIGHT_IS_CURRENT}" == "1" ]]; then
    SKIP_HEIGHT_SAMPLES=1
    SKIP_HEIGHT_ENSEMBLE=1
    echo "[update_dynamic] Height outputs unchanged; skipped all .yts scanning."
  fi
fi

if [[ "${SKIP_DYNAMIC}" == "0" || "${SKIP_DYNAMIC}" == "false" ]]; then
  echo "[update_dynamic] [1/3] Processing dynamic growth samples..."
  python3 "${SCRIPT_DIR}/process_dynamic_growth.py" \
    --sop-root "${SOP_ROOT}" \
    --published-dir "${PUBLISHED_DIR}" \
    --manifests-dir "${MANIFESTS_DIR}" \
    "${EXTRA_ARGS[@]}" \
    "${PASSTHROUGH_ARGS[@]}"
fi

HEIGHT_CLI_ARGS=()
if [[ -n "${HEIGHT_MAX_SAMPLES}" ]]; then
  HEIGHT_CLI_ARGS+=(--max-samples-per-group "${HEIGHT_MAX_SAMPLES}")
fi

if [[ "${SKIP_HEIGHT_SAMPLES}" == "0" || "${SKIP_HEIGHT_SAMPLES}" == "false" ]]; then
  echo "[update_dynamic] [2/3] Processing height timeseries (.yts -> sample measures)..."
  for raw_dir_name in "${RAW_DIRS_ARRAY[@]}"; do
    if [[ "${raw_dir_name}" = /* ]]; then
      raw_path="${raw_dir_name}"
    else
      raw_path="${SOP_ROOT}/${raw_dir_name}"
    fi
    [[ -d "${raw_path}" ]] || continue
    python3 "${SCRIPT_DIR}/process_height_timeseries.py" \
      --root "${raw_path}" \
      --out-root "${SOP_ROOT}/processed_height_timeseries" \
      "${HEIGHT_CLI_ARGS[@]}"
  done
fi

if [[ "${SKIP_HEIGHT_ENSEMBLE}" == "0" || "${SKIP_HEIGHT_ENSEMBLE}" == "false" ]]; then
  echo "[update_dynamic] [3/3] Processing height ensemble timeseries (.yts -> ensemble averages)..."
  for raw_dir_name in "${RAW_DIRS_ARRAY[@]}"; do
    if [[ "${raw_dir_name}" = /* ]]; then
      raw_path="${raw_dir_name}"
    else
      raw_path="${SOP_ROOT}/${raw_dir_name}"
    fi
    [[ -d "${raw_path}" ]] || continue
    python3 "${SCRIPT_DIR}/process_height_ensemble_series.py" \
      --root "${raw_path}" \
      --out-root "${SOP_ROOT}/processed_height_timeseries" \
      --min-count "${HEIGHT_MIN_COUNT}" \
      "${HEIGHT_CLI_ARGS[@]}"
  done
fi

if [[ "${SKIP_HEIGHT_SAMPLES}" == "0" && "${SKIP_HEIGHT_ENSEMBLE}" == "0" ]]; then
  printf '%s\n' "${HEIGHT_CONFIG}" > "${HEIGHT_COMPLETE_MARKER}.tmp"
  mv "${HEIGHT_COMPLETE_MARKER}.tmp" "${HEIGHT_COMPLETE_MARKER}"
fi

echo "[update_dynamic] All tasks finished successfully."
