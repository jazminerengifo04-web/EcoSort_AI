# Detector de residuos para EcoSort

Esta carpeta contiene la adaptación local de Mask R-CNN para separar objetos de papel, cartón y plástico. Las demás categorías de TACO se asignan a Background y el modelo las ignora. El mapeo está en taco_config/map_ecosort.csv.

El clasificador MobileNet que usa la página ya está entrenado. Mask R-CNN es un modelo independiente: hasta que se ejecute el entrenamiento de esta guía, la página seguirá clasificando imágenes y mostrará la segmentación como no disponible.

## Datos requeridos

Se necesita el conjunto original de TACO con:

- annotations.json
- las carpetas batch_1 a batch_15

En este equipo está disponible en ../TACO-master/taco_imagenes, relativo a la raíz de EcoSort_AI. Si TACO está en otra ruta, usa esa ruta en la variable TACO_DATA de los comandos siguientes. El conjunto contiene 1.500 imágenes y anotaciones de instancias; los recortes usados por MobileNet no sirven para entrenar segmentación.

## Entrenar con la GPU NVIDIA

En este equipo hay una NVIDIA RTX 2060 de 6 GB. Para usarla desde Docker se requiere Docker Compose compatible con reservas GPU y NVIDIA Container Toolkit configurado en el daemon. La variante GPU usa la imagen oficial `tensorflow/tensorflow:1.15.5-gpu-py3-jupyter`, que mantiene el TensorFlow/CUDA antiguo que necesita el código original. El controlador del host puede ser más reciente; Docker debe exponer la GPU al contenedor.

Desde la raíz de EcoSort_AI ejecuta:

    bash Tarea02/taco_detector/entrenar_gpu.sh

Por defecto, el script busca TACO en `../TACO-master/taco_imagenes`, comprueba que TensorFlow detecte la GPU dentro del contenedor, genera un split reproducible 70/15/15 si aún no existe, entrena las capas de clasificación y máscaras, afina la red completa y evalúa el split de prueba. Los checkpoints quedan en `Tarea02/taco_detector/models/logs/`; el registro de entrenamiento y evaluación queda en `Tarea02/taco_detector/models/entrenamiento_gpu_*.log`.

Si TACO está en otra ruta:

    TACO_DATA="/ruta/a/taco_imagenes" bash Tarea02/taco_detector/entrenar_gpu.sh

El entrenamiento puede tardar varias horas. Se usa batch de 1 por los 6 GB de VRAM. Puedes ajustar los valores sin editar el script, por ejemplo `STEPS_PER_EPOCH=50 EPOCHS_HEADS=10 EPOCHS_TOTAL=20 bash Tarea02/taco_detector/entrenar_gpu.sh`. `EPOCHS_TOTAL` es la época final total, no las épocas adicionales. Si necesitas recrear una partición ya existente, define `FORCE_SPLIT=1`.

El resultado de la evaluación es el que debe citarse en el informe; hasta que el script termine no existe una métrica ni un checkpoint propio que reportar.

## Entorno CPU alternativo

Desde la raíz de EcoSort_AI:

    docker compose -f Tarea02/docker-compose.ecosort.yml build detector
    TACO_DATA="$(realpath ../TACO-master/taco_imagenes)"
    MODELS="$(pwd)/Tarea02/taco_detector/models"

El contenedor usa Python 3.7 y TensorFlow 1.15 para mantener el código original de TACO aislado del resto del proyecto.

## Crear los splits

El split por imágenes usa una semilla fija. La distribución predeterminada reserva 15 % para prueba y 15 % para validación:

    docker run --rm --entrypoint python -v "$TACO_DATA:/data" ecosort-taco split_dataset.py --dataset_dir=/data --nr_trials=1 --seed=42 --test_percentage=15 --val_percentage=15

Los archivos annotations_0_train.json, annotations_0_val.json y annotations_0_test.json se guardan junto al conjunto TACO.

## Entrenar

Primero se ajustan las capas de clasificación y máscaras, después se afina el modelo completo:

    docker run --rm -v "$TACO_DATA:/data" -v "$MODELS:/opt/ecosort/taco_detector/models" ecosort-taco train --model=coco --dataset=/data --class_map=taco_config/map_ecosort.csv --round=0 --layers=heads --epochs=20 --batch-size=1 --steps-per-epoch=100
    docker run --rm -v "$TACO_DATA:/data" -v "$MODELS:/opt/ecosort/taco_detector/models" ecosort-taco train --model=last --dataset=/data --class_map=taco_config/map_ecosort.csv --round=0 --layers=all --epochs=45 --batch-size=1 --steps-per-epoch=100 --lrate=0.0001

El primer comando descarga los pesos COCO de Matterport si aún no están en models/mask_rcnn_coco.h5. El entrenamiento corre en CPU y puede tardar mucho más que en GPU. Los checkpoints y los metadatos quedan bajo Tarea02/taco_detector/models/logs/.

## Evaluar el conjunto reservado

    docker run --rm -v "$TACO_DATA:/data" -v "$MODELS:/opt/ecosort/taco_detector/models" ecosort-taco evaluate --model=last --dataset=/data --class_map=taco_config/map_ecosort.csv --round=0

La evaluación informa las métricas COCO de cajas y máscaras para el split de prueba. No uses fotos del entrenamiento para reportar exactitud de generalización.

## Usar la segmentación en la web

Después del entrenamiento, desde la raíz de EcoSort_AI:

    docker compose -f Tarea02/docker-compose.ecosort.yml -f Tarea02/docker-compose.gpu.yml up --build

Abre http://localhost:8000. La web clasifica en el navegador y envía la imagen al servicio local localhost:8001 solo cuando se pulsa Segmentar objetos. El servicio carga el último checkpoint TACO disponible. Las imágenes no salen del equipo.

Si el entrenamiento aún no se ejecutó, la clasificación sigue funcionando y la web informa que faltan los pesos. El límite del servicio es 12 MB y 16 megapíxeles por imagen. Para ver errores del detector:

    docker compose -f Tarea02/docker-compose.ecosort.yml logs detector

## Alcance y licencias

La segmentación contempla solo papel, cartón y plástico. Metal, vidrio, residuos orgánicos y categorías ambiguas se dejan como Background; no se deben presentar como materiales identificados. El código importado de TACO conserva su licencia MIT y NOTICE. La licencia del código no reemplaza la licencia individual de cada foto.
