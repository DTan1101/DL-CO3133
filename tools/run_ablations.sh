#!/usr/bin/env bash
# Chạy nhiều thí nghiệm song song trên MỘT GPU, có hàng đợi và cổng bộ nhớ.
#
#   bash tools/run_ablations.sh                          # toàn bộ configs/ablations, 3 việc cùng lúc
#   JOBS=2 SEEDS="0 1 2" bash tools/run_ablations.sh     # 2 việc, 3 hạt giống mỗi thí nghiệm
#   CONFIGS="configs/e*.yaml" bash tools/run_ablations.sh # chạy nhóm thí nghiệm chính E0--E6
#   FORCE=1 bash tools/run_ablations.sh                  # chạy lại cả những thí nghiệm đã xong
#
# Biến môi trường:
#   JOBS=3          số thí nghiệm chạy đồng thời
#   WORKERS=4       num_workers của mỗi thí nghiệm (16 core / JOBS)
#   SEEDS="0"       danh sách hạt giống truyền cho --seeds
#   MIN_FREE_MB     chỉ khởi động việc mới khi GPU còn trống hơn mức này (mặc định 2800)
#   MIN_FREE_RAM_MB chỉ khởi động việc mới khi RAM còn trống hơn mức này (mặc định 5000)
#   STAGGER=25      giãn cách giây giữa hai lần khởi động để số đo bộ nhớ đáng tin
#   DRY_RUN=1       chỉ in hàng đợi rồi thoát, không huấn luyện
#   PYTHON          trình thông dịch (mặc định python)
set -uo pipefail
cd "$(dirname "$0")/.."

JOBS=${JOBS:-3}
WORKERS=${WORKERS:-4}
SEEDS=${SEEDS:-0}
MIN_FREE_MB=${MIN_FREE_MB:-2800}
MIN_FREE_RAM_MB=${MIN_FREE_RAM_MB:-5000}
STAGGER=${STAGGER:-25}
FORCE=${FORCE:-0}
DRY_RUN=${DRY_RUN:-0}
PYTHON=${PYTHON:-python}
CONFIGS=${CONFIGS:-"configs/ablations/*.yaml"}
LOG_DIR=${LOG_DIR:-checkpoints/_logs}
EXTRA_SET=${EXTRA_SET:-}

# Giảm bộ nhớ "giữ" của caching allocator -> nhiều tiến trình cùng GPU dễ sống hơn.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Mỗi tiến trình chỉ lấy vài luồng BLAS, tránh giành CPU với các worker của DataLoader.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=$OMP_NUM_THREADS

mkdir -p "$LOG_DIR"
shopt -s nullglob
# shellcheck disable=SC2206
CONFIG_LIST=( $CONFIGS )
if (( ${#CONFIG_LIST[@]} == 0 )); then
  echo "Không có file cấu hình nào khớp: $CONFIGS" >&2; exit 1
fi

echo "== Chuẩn bị =="
# 1) Tạo phân chia train/val/test MỘT lần (tránh nhiều tiến trình cùng ghi file).
$PYTHON -m datasets.preprocessing_data --root datasets/Oxford-IIIT_Pet_Dataset || exit 1
# 2) Nạp sẵn trọng số ImageNet của mọi backbone được dùng (tránh tải song song gây hỏng cache)
#    và đồng thời kiểm tra mọi cấu hình đọc được. In ra "config<TAB>tên thí nghiệm".
MANIFEST=$(EXTRA_SET="$EXTRA_SET" $PYTHON - "${CONFIG_LIST[@]}" << 'PYEOF'
import os
import sys
from pathlib import PathCO

sys.path.insert(0, ".")
from utils.utils import REPO_ROOT, apply_overrides, load_config
from models.backbone import create_backbone

overrides = os.environ.get("EXTRA_SET", "").split()
paths = [p for p in sys.argv[1:] if not p.endswith("_base_.yaml")]
cfgs = [(p, apply_overrides(load_config(p), overrides)) for p in paths]

for name in sorted({str(c.model.backbone) for _, c in cfgs}):
    create_backbone(name, pretrained=True)
    print(f"# đã nạp sẵn trọng số: {name}", file=sys.stderr)

for path, cfg in cfgs:
    root = Path(cfg.output.get("root", "checkpoints"))
    if not root.is_absolute():
        root = REPO_ROOT / root
    print(f"{path}\t{cfg.name}\t{root / str(cfg.name) / 'summary.json'}")
PYEOF
) || exit 1

free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
free_ram_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }

declare -a QUEUE_CFG QUEUE_NAME QUEUE_SUMMARY
skipped=0
while IFS=$'\t' read -r cfg name summary; do
  [[ -z "${cfg:-}" ]] && continue
  if (( FORCE == 0 )) && [[ -f "$summary" ]]; then
    skipped=$((skipped + 1)); continue
  fi
  QUEUE_CFG+=("$cfg"); QUEUE_NAME+=("$name"); QUEUE_SUMMARY+=("$summary")
done <<< "$MANIFEST"

total=${#QUEUE_CFG[@]}
echo "== Hàng đợi: $total thí nghiệm (bỏ qua $skipped đã có summary.json) =="
echo "   JOBS=$JOBS  WORKERS=$WORKERS  SEEDS='$SEEDS'  GPU trống=$(free_mb) MB  RAM trống=$(free_ram_mb) MB"
(( total == 0 )) && { echo "Không còn gì để chạy."; exit 0; }

if (( DRY_RUN == 1 )); then
  for i in "${!QUEUE_NAME[@]}"; do
    printf "  %2d. %-32s %s\n" "$((i + 1))" "${QUEUE_NAME[$i]}" "${QUEUE_CFG[$i]}"
  done
  echo "(DRY_RUN=1: chưa chạy gì. Bỏ DRY_RUN để huấn luyện.)"
  exit 0
fi

started=0
for i in "${!QUEUE_CFG[@]}"; do
  cfg=${QUEUE_CFG[$i]}; name=${QUEUE_NAME[$i]}

  # Chờ có chỗ trong hàng đợi.
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n; done
  # Chờ GPU và RAM đủ trống. RAM là ràng buộc thật khi chạy song song: mỗi loader
  # chuyển batch qua shared memory, nên nhiều tiến trình có thể làm hệ thống OOM.
  while (( $(free_mb) < MIN_FREE_MB )) || (( $(free_ram_mb) < MIN_FREE_RAM_MB )); do
    echo "   [chờ] GPU trống $(free_mb) MB (cần $MIN_FREE_MB), RAM trống $(free_ram_mb) MB (cần $MIN_FREE_RAM_MB); đợi 20s..."
    sleep 20
  done

  started=$((started + 1))
  echo "[$started/$total] khởi động $name  (log: $LOG_DIR/$name.log)"
  # shellcheck disable=SC2086
  $PYTHON tools/train.py --config "$cfg" --seeds $SEEDS --workers "$WORKERS" \
      ${EXTRA_SET:+--set $EXTRA_SET} > "$LOG_DIR/$name.log" 2>&1 &
  sleep "$STAGGER"
done
wait

echo "== Kết quả =="
fail=0
for i in "${!QUEUE_NAME[@]}"; do
  name=${QUEUE_NAME[$i]}
  if [[ -f "${QUEUE_SUMMARY[$i]}" ]]; then
    echo "  ✓ $name"
  else
    echo "  ✗ $name  -> xem $LOG_DIR/$name.log"; fail=$((fail + 1))
  fi
done
(( fail > 0 )) && echo "$fail thí nghiệm chưa hoàn tất."

# Tổng hợp theo đúng thư mục kết quả đang dùng (có thể bị EXTRA_SET ghi đè).
OUT_ROOT=$(dirname "$(dirname "${QUEUE_SUMMARY[0]}")")
shopt -s nullglob
SWEEPS=( "$OUT_ROOT"/*/seed*/sweep_test.json )
if (( ${#SWEEPS[@]} > 0 )); then
  $PYTHON tools/eval.py --aggregate "$OUT_ROOT/*/seed*/sweep_test.json" --latex \
    | tee "$LOG_DIR/bang_tong_hop.txt"
else
  echo "(chưa có sweep_test.json nào để tổng hợp)"
fi
exit $(( fail > 0 ))
