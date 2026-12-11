#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

TACO_DATA="${TACO_DATA:-$ROOT_DIR/../TACO-master/taco_imagenes}"
MODEL_DIR="$ROOT_DIR/Tarea02/taco_detector/models"
LOG_FILE="$MODEL_DIR/entrenamiento_gpu_$(date +%Y%m%d_%H%M%S).log"
EPOCHS_HEADS="${EPOCHS_HEADS:-20}"
EPOCHS_TOTAL="${EPOCHS_TOTAL:-45}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-100}"
FORCE_SPLIT="${FORCE_SPLIT:-0}"

COMPOSE=(docker compose \
  -f Tarea02/docker-compose.ecosort.yml \
  -f Tarea02/docker-compose.gpu.yml)

if [[ ! -f "$TACO_DATA/annotations.json" ]]; then
  echo "No encuentro $TACO_DATA/annotations.json" >&2
  echo "Indica la carpeta con TACO usando: TACO_DATA=/ruta/taco_imagenes $0" >&2
  exit 2
fi

for batch in {1..15}; do
  if [[ ! -d "$TACO_DATA/batch_$batch" ]]; then
    echo "Falta $TACO_DATA/batch_$batch" >&2
    exit 2
  fi
done

mkdir -p "$MODEL_DIR"

echo "Construyendo imagen Mask R-CNN con CUDA..."
"${COMPOSE[@]}" build detector

echo "Comprobando que TensorFlow vea la RTX 2060..."
"${COMPOSE[@]}" run --rm --no-deps --entrypoint python detector -c \
  'import tensorflow as tf; available=tf.test.is_gpu_available(cuda_only=True); print("TensorFlow GPU disponible:", available); assert available, "TensorFlow no detecta la GPU dentro de Docker"'

if [[ "$FORCE_SPLIT" == "1" || \
      ! -f "$TACO_DATA/annotations_0_train.json" || \
      ! -f "$TACO_DATA/annotations_0_val.json" || \
      ! -f "$TACO_DATA/annotations_0_test.json" ]]; then
  echo "Creando splits reproducibles (semilla 42; 70/15/15)..."
  "${COMPOSE[@]}" run --rm --no-deps \
    -v "$TACO_DATA:/data" \
    --entrypoint python detector split_dataset.py \
    --dataset_dir=/data --nr_trials=1 --seed=42 \
    --test_percentage=15 --val_percentage=15
else
  echo "Se conservan los splits existentes de TACO. Usa FORCE_SPLIT=1 para regenerarlos."
fi

run_detector() {
  "${COMPOSE[@]}" run --rm --no-deps \
    -v "$TACO_DATA:/data" \
    --entrypoint python detector detector.py "$@"
}

echo "Iniciando entrenamiento. Registro: $LOG_FILE"
run_detector train --model=coco --dataset=/data \
  --class_map=taco_config/map_ecosort.csv --round=0 \
  --layers=heads --epochs="$EPOCHS_HEADS" --batch-size=1 \
  --steps-per-epoch="$STEPS_PER_EPOCH" \
  2>&1 | tee -a "$LOG_FILE"

run_detector train --model=last --dataset=/data \
  --class_map=taco_config/map_ecosort.csv --round=0 \
  --layers=all --epochs="$EPOCHS_TOTAL" --batch-size=1 \
  --steps-per-epoch="$STEPS_PER_EPOCH" --lrate=0.0001 \
  2>&1 | tee -a "$LOG_FILE"

echo "Evaluando el split de prueba reservado."
run_detector evaluate --model=last --dataset=/data \
  --class_map=taco_config/map_ecosort.csv --round=0 \
  2>&1 | tee -a "$LOG_FILE"

echo "Listo. Revisa el checkpoint en $MODEL_DIR/logs y las métricas en $LOG_FILE"
