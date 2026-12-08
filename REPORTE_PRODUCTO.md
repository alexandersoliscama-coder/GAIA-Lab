# Reporte del producto: Alpaka

Pronóstico de montaña a 3 km para apoyar el resguardo nocturno y la planificación del pastoreo en la puna.

> **Plantilla.** Copia este archivo a la raíz del repositorio de tu equipo y responde cada sección. Sé breve y concreto: 1 a 2 párrafos por pregunta, con números donde puedas. El jurado lo lee durante la preselección.

**Integrantes:** Yeremi Alexander Camacho Solís, Álvaro Rodrigo Ayon Chinga, Joseph Alí Huamanyauri Hernandez, Gabriel Dimas Gordillo Rodríguez

**Producto:** Alpaka (se ejecuta en local, ver README).
**Video pitch:** [link]

---

## 1. ¿Qué modelo o arquitectura usaron?

Describe tu modelo de downscaling: arquitectura (por ejemplo, CNN, U-Net, ConvLSTM, transformer), qué entradas usa (horas del GFS, relieve, variables extra creadas a partir de la data oficial), la función de pérdida y cómo validaste (qué corte temporal).

Usamos un **ensamble de 35 redes convolucionales (CNN) pequeñas** en tres familias (Net, NetR, NetH), que corrigen el pronóstico del GFS en lugar de predecir el campo desde cero: el GFS (17×13) se interpola bilinealmente a la grilla de 3 km (70×35) y la red aprende la corrección sobre esa base. Las entradas son una ventana de 3 pasos del GFS [t-2, t-1, t] con las 4 variables (HR, T, U, V), la hora UTC (con 3 armónicos en NetH) y el relieve (DEM) como entrada estática. No usamos datos externos a los oficiales. NetR y NetH se entrenan con una pérdida alineada a la métrica oficial (RMSE normalizado por variable) y Net con MSE. La mezcla final es 0.25 Net + 0.25 NetR + 0.50 NetH.

Validamos con **corte temporal**, nunca mezclando fechas: V1 entrena con datos anteriores al 2024-06-01 y valida en junio; V2 entrena con datos anteriores al 2024-06-16 y valida del 16 al 30 de junio. Con una semilla por familia, la mezcla da 0.4524 en V1 y 0.4685 en V2, por encima de cada familia sola y de la referencia GFS + corrección media (0.3040 y 0.3172).

| | |
|---|---|
| Arquitectura | Ensamble de 35 CNN (Net, NetR, NetH) que corrigen el GFS interpolado a 3 km |
| Parámetros / tamaño de los pesos | ~9.7 M de parámetros (Net 144 k, NetR 329 k, NetH 332 k por red) / 40.1 MB |
| Score en el leaderboard público | 0.49197 |
| Score en tu validación local | V1 0.4524 · V2 0.4685 (1 semilla por familia) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~4 s en CPU de 2 hilos (170 h en ~27 s), ~630 MB de RAM, sin GPU |

## 2. ¿Para quién es y qué problema le resuelve?

El producto está dirigido a criadores de alpacas y ovinos de la puna. Antes de anochecer, el criador decide si resguarda el ganado en el cobertizo. Por la mañana, elige dónde llevarlo a pastar. Si considera quemar pastos, necesita saber si el fuego podría salirse de control. La app estima ese riesgo con los datos de las 13:00, hora de Lima, y la tarjeta de cobertizo ya muestra la hora prevista de la temperatura mínima. Una mala decisión puede dejar al ganado expuesto al frío, hacerle perder tiempo al mover los animales o dañar los pastos si el fuego se propaga.

**Lo que pidió el familiar.** En la consulta inicial, un familiar de un integrante pidió saber dónde llevar el ganado si se espera una helada en la parte alta. También pidió recibir avisos con una semana de anticipación por SMS o WhatsApp. Está pendiente una entrevista directa con un criador.

## 3. ¿Cuál es la propuesta de valor del producto?

Alpaka traduce el pronóstico a decisiones para el criador. Indica si conviene usar el cobertizo esa noche, dónde pastorear al día siguiente y qué riesgo hay de que se propague una quema. La comparación entre la pampa alta y la quebrada baja muestra las temperaturas, la helada prevista y el motivo de la recomendación. El pronóstico del modelo se muestra en celdas de 3 km por lado, frente a los aproximadamente 27 km del GFS.

En la vista «Ver próximos 7 días», el criador puede consultar la zona sugerida para pastorear y el pronóstico de helada nocturna de cada fecha cuando hay datos suficientes. Desde la app también puede abrir WhatsApp con un mensaje preparado para compartir el pronóstico del sector.

## 4. ¿Por qué tu producto es diferente a algo usual?

La app responde tres preguntas del criador: si conviene resguardar el ganado, dónde llevarlo a pastar y qué riesgo hay de que una quema se salga de control. Para el pastoreo, compara las zonas alta y baja con las salidas del modelo, pues en noches frías el aire frío puede acumularse en las partes bajas. La app indica la fuente de los umbrales e identifica cuáles fueron adaptados. La app muestra la acción sugerida y el motivo para que el criador pueda valorar esa información junto con lo que conoce del terreno.

## 5. ¿Cómo usa el producto la salida de tu modelo?

El flujo descarga el pronóstico horario global GFS (~27 km, grilla `17×13`) desde Open-Meteo con caché local (`app/gfs_forecast.py`) y arma ventanas de 3 horas (`[t-2, t-1, t]`). Nuestro modelo neuronal (`Net`, `models/modelo.pt`) combina esas ventanas con la codificación cíclica de la hora y el relieve estático SRTM (`data/static.npz`) para generar mapas horarios a **3 km** (`70×35` celdas) de `RH, T, U, V` en hora de Lima (`UTC - 5`), filtrados por defecto a `3800–4800 m` (rango configurable en la app; Pulgar Vidal ubica la puna entre `4000` y `4800 m`). Sobre esos mapas, `app/motor.py` genera tres recomendaciones para cinco sectores de Áncash:

* **Cobertizo esta noche (`18:00–07:00`):** evalúa la temperatura mínima nocturna (`≤ 0 °C` rojo según Senamhi-FAO / Da Motta; `≤ máx(2 °C, MAE)` ámbar) y el índice de enfriamiento (Nixon-Smith / FAO-56).
* **Pastoreo mañana (`07:00–17:00`):** compara la zona alta con la zona baja dentro del rango altitudinal sin asumir que abajo hace menos frío, evaluando la temperatura real y el enfriamiento diurno tras descartar laderas con helada de madrugada (`00:00–07:00`).
* **Riesgo de quema (`13:00`):** combina `HR < 40 %` con el índice de Fosberg (`FFWI ≥ 50` en rojo).

Además, la aplicación muestra la comparación directa entre el pronóstico grueso GFS (~27 km) y el downscaling a 3 km del modelo, y permite ejecutar todo el flujo tanto en tiempo real como con fechas pasadas. Alrededor del modelo sumamos dos fuentes complementarias: **percentiles locales (`p90` y `p97` en `models/chill_percentiles.npz`)** del **índice de enfriamiento** (que combina temperatura y viento) calculados en seco (`R = 0`) sobre 111 noches de entrenamiento (18 feb – 30 jun 2024) para calibrar la alerta al microclima local sin falsas alarmas por lluvia; y la **precipitación horaria auxiliar del GFS** consultada solo en los 5 sectores para mostrar aparte la lluvia acumulada de 24 h como agravante y contar días secos consecutivos (`< 1 mm/día`, criterio ETCCDI) en los últimos 15 días (precaución de quema desde `≥ 10` días).

## 6. Limitaciones y próximos pasos

El viento presentó el mayor error normalizado (**0,61 en U y 0,74 en V**, frente a **0,37 en humedad relativa y 0,435 en temperatura**). El modelo subestimó la humedad relativa entre **1 y 3 puntos porcentuales** y, en el análisis horario, presentó un error bajo a las **00:00 UTC**. Los ajustes en las mezclas de redes, la calibración y el entrenamiento ensayados no superaron el puntaje público de **0,49197**. En Alpaka, la grilla de **3 km** puede pasar por alto variaciones en quebradas estrechas (resolución efectiva de unos **20 km** según la referencia de **7Δx**, Skamarock, 2004). Los percentiles locales de enfriamiento se estimaron con **111 noches de febrero a junio de 2024** y la lluvia acumulada y los días secos se calculan con datos del GFS (~27 km). Los días 4 a 7 son orientativos y compartir por WhatsApp requiere que el usuario envíe el mensaje.

A partir de la sugerencia del mentor Corcuera, se propone evaluar un enfoque de superresolución inspirado en el artículo base: un modelo con una **rama dedicada al relieve y una función de pérdida ponderada por región**, junto con entradas dinámicas para el viento, como su rapidez y el ascenso orográfico. Se mantiene el modelo de la entrega final porque estos cambios requerirían reentrenar, generar un nuevo envío y volver a integrar el modelo en la app. Para Alpaka quedan como próximos pasos la validación en campo con criadores de Áncash, la ampliación de la calibración a otras épocas del año y el envío automático de avisos.
