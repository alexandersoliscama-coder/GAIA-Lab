# Bitácora

Validación oficial = sección 9 del notebook de validación. Entre corridas separadas hay ruido de ~0.01 en V1 y V2.

| Prueba | V1 | V2 | Kaggle | Resultado |
|---|---|---|---|---|
| Climatología | 0.0777 | 0.1548 | | línea base |
| GFS interpolado | -0.1284 | -0.1325 | | línea base |
| GFS + corrección media | 0.3040 | 0.3172 | | línea base |
| Starter (semilla 42) | 0.4077 | 0.4335 | 0.42782 | línea base |
| Corrección sobre GFS, 1 sem., 25 ép. | 0.4312 | 0.4441 | | adoptado |
| Idem, 5 sem., 25 ép. | 0.4486 | 0.4619 | | adoptado |
| Idem, 5 sem., 40 ép. | 0.4525 | 0.4687 | 0.48673 (10 sem., toda la data) | adoptado |
| 6 horas de historia | 0.4166 | 0.4425 | | descartado |
| GFS como entrada | 0.4304 | 0.4462 | | descartado |
| 60 épocas, 1 sem. | 0.4181 | 0.4437 | | descartado |
| Mezcla con starter (0.5 / 0.7) | 0.4483 / 0.4546 | 0.4626 / 0.4679 | | descartado |
| Pérdida de la métrica, 3 sem. | 0.4454 | 0.4608 | | sin ganancia |
| Decoder residual + pérdida métrica, 3 sem. | 0.4503 | 0.4684 | mezcla con base: 0.48966 / 0.49106 | adoptado |
| Peso por recencia x3 | 0.4453 | 0.4691 | | descartado |
| Corrección media reciente (30 d) | 0.4502 | 0.4692 | | descartado |
| Gradientes del relieve | 0.4445 | 0.4671 | | descartado |
| Suavizado temporal de predicciones | 0.4377 | 0.4576 | | descartado (empeora) |
| NetH (3 armónicos de la hora), solo V2 | | 0.4619 (control 0.4576; mezcla 0.4648) | mix3: 0.49197 | adoptado |
| Peso x2 al viento y red w=128 (PC, métrica local) | | | | descartados |
| Media móvil exponencial de pesos (EMA) | +0.0004 | +0.0001 | | descartado (dentro del ruido) |
| Peso x3 a las horas evaluadas (00, 03, ... 21 UTC) | -0.0015 | -0.0052 | | descartado (empeora) |
| Pesos de mezcla por variable (RH, T, U, V) | | | | descartado (sin ganancia) |
| Recorte físico de RH a [0, 100] | +0.0001 | | | descartado (ruido) |
| Calibración alfa de la corrección | +0.0015 | +0.0010 | | descartado (inestable entre cortes) |
| Receta de entrenamiento: lr 1e-3 (2 sem.) | -0.0014 | -0.0027 | | descartado |
| Receta de entrenamiento: lr 4e-3 (2 sem.) | -0.0032 | -0.0026 | | descartado |
| Receta de entrenamiento: lote 64 con lr 3e-3 (2 sem.) | -0.0011 | -0.0059 | | descartado |
| Receta de entrenamiento: weight decay 1e-3 (2 sem.) | +0.0000 | +0.0000 | | descartado (sin efecto) |
| Receta de entrenamiento: ruido gaussiano 0.05 en la entrada (2 sem.) | -0.0004 | -0.0017 | | descartado |
| Receta de entrenamiento: ancho 32 en lugar de 64 (2 sem.) | -0.0066 | -0.0152 | | descartado (empeora) |
| Corrida final reproducible (35 redes, mezcla 0.25/0.25/0.50; V1/V2 con 1 sem. por familia) | 0.4524 | 0.4685 | 0.49197 (idéntico al mix3) | adoptado: notebook, pesos y stats de la misma corrida (PR #20) |
Mejor envío: submission_mix3 = 0.25 base + 0.25 residual + 0.50 NetH, Public Score 0.49197. Reproducido sin cambios por train/submission_notebook.ipynb (Public Score 0.49197), con pesos y stats de esa misma corrida en models/.
