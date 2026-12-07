
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

# Rutas del modelo y la fotografía
ruta_modelo = Path("inference_graph/inference_graph/saved_model")
ruta_imagen = "C:\\Users\\richa\\Desktop\\UNAMBA\\SEMESTRES\\SEMESTRE VIII\\FUNDAMENTOS DE IA\\INVESTIGACION\\CODIGO\\data\\baches-carreteras\\train\\pothole_dataset_1_train_image128.jpg"

# Cargar Mask R-CNN
print("Cargando modelo...", flush=True)
modelo = tf.saved_model.load(str(ruta_modelo))
inferencia = modelo.signatures["serving_default"]

# Obtener entrada esperada
entradas = inferencia.structured_input_signature[1]
nombre_entrada, especificacion = next(iter(entradas.items()))

# Leer fotografía
imagen = cv2.imread(ruta_imagen)

if imagen is None:
    raise FileNotFoundError("No se encontró la imagen")

# Preparar imagen RGB
rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

# Ajustar tamaño si el modelo exige dimensiones fijas
forma = especificacion.shape
if forma[1] is not None and forma[2] is not None:
    rgb = cv2.resize(rgb, (int(forma[2]), int(forma[1])))

alto, ancho = rgb.shape[:2]
entrada = tf.convert_to_tensor(
    rgb[np.newaxis, ...],
    dtype=especificacion.dtype
)

# Ejecutar predicción
print("Iniciando detección...", flush=True)
salida = inferencia(**{nombre_entrada: entrada})

print("Inferencia terminada")
print("Salidas disponibles:", list(salida.keys()))

# Extraer predicciones
cajas = salida["detection_boxes"][0].numpy()
confianzas = salida["detection_scores"][0].numpy()
mascaras = salida["detection_masks"][0].numpy()

cantidad = int(salida["num_detections"][0].numpy())

# Preparar imágenes de resultados
resultado = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
mascara_total = np.zeros((alto, ancho), dtype=np.uint8)

detectados = 0
umbral = 0.25

# Procesar cada detección
for i in range(min(cantidad, len(confianzas))):

    confianza = float(confianzas[i])

    if confianza < umbral:
        continue

    ymin, xmin, ymax, xmax = cajas[i]

    x1 = max(0, int(xmin * ancho))
    x2 = min(ancho, int(xmax * ancho))
    y1 = max(0, int(ymin * alto))
    y2 = min(alto, int(ymax * alto))

    if x2 <= x1 or y2 <= y1:
        continue

    # Convertir máscara del objeto a tamaño de imagen
    mascara = cv2.resize(
        mascaras[i],
        (x2 - x1, y2 - y1)
    )

    mascara = (mascara > 0.5).astype(np.uint8)

    # Guardar región en máscara general
    region_mascara = mascara_total[y1:y2, x1:x2]
    region_mascara[mascara == 1] = 255

    # Pintar región del bache
    region = resultado[y1:y2, x1:x2].copy()
    color = np.zeros_like(region)
    color[:] = (0, 0, 255)

    mezcla = cv2.addWeighted(region, 0.5, color, 0.5, 0)
    region[mascara == 1] = mezcla[mascara == 1]

    resultado[y1:y2, x1:x2] = region

    # Dibujar contorno
    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contorno in contornos:
        contorno[:, :, 0] += x1
        contorno[:, :, 1] += y1

    cv2.drawContours(
        resultado, contornos, -1, (0, 255, 0), 2
    )

    detectados += 1
    print(f"Bache {detectados}: {confianza:.2%}")

# Guardar resultados
cv2.imwrite("resultado_maskrcnn.jpg", resultado)
cv2.imwrite("mascara_bache.png", mascara_total)

print("Baches detectados:", detectados)
print("Archivos guardados correctamente")
