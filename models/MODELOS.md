# Modelos para la app

Predicción final = 0.25 x Base + 0.25 x Residual + 0.50 x NetH
(cada familia es el promedio simple de sus semillas). Public Score: 0.49197.

Cada red predice: GFS_3km + corr_media[hora] + salida x corr_sd
en unidades originales (RH en %, T en K, U y V en m/s).

Entrada: ventana GFS de 3 horas (t-2, t-1, t), forma (3,17,13,4),
normalizada con (X - mu_x) / sd_x, y la hora UTC (0 a 23).
GFS_3km = interpolación bilineal a la grilla 70x35.

models/stats.pt: mu_x, sd_x, corr_media (24,70,35,4), corr_sd (4,). Se calculan con toda la data de entrenamiento y sirven para las tres familias.

| Carpeta | Clase | Archivos | Semillas | Épocas |
|---|---|---|---|---|
| models/base | Net (la del starter) | modelo_base_s0 a s9 | 10 (semillas 42 a 51) | 40 |
| models/residual | NetR(3) | modelo_residual_s0 a s14 | 15 (semillas 42 a 56) | 25 |
| models/h | NetH(3) | modelo_h_s0 a s9 | 10 (semillas 57 a 66) | 25 |

Los pesos, stats.pt y el submission salen de la misma corrida de train/submission_notebook.ipynb (con salidas guardadas).

Para cargar y predecir en la app, usar app/modelo_gaia.py: `modelos = cargar_modelos()` y `predecir(Xw, times, modelos)`. Entrada Xw (N,3,17,13,4) y times 'YYYYMMDDHH'; salida float32 (N,70,35,4) con canales [RH, T(K), U, V]. Las clases (Net, NetR, NetH) están en app/modelo_gaia.py y en train/submission_notebook.ipynb.

Rendimiento medido en CPU de 2 hilos: 170 horas con las 35 redes tardan ~26-29 s (unos 4 s para 24 horas) y el pico de RAM es ~630 MB. Si hay que ir más rápido se pueden usar menos semillas, perdiendo algo de precisión.