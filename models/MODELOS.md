# Modelos para la app

Predicción final = 0.25 x Base + 0.25 x Residual + 0.50 x NetH
(cada familia es el promedio simple de sus semillas)

Cada red predice: GFS_3km + corr_media[hora] + salida x corr_sd
en unidades originales (RH en %, T en K, U y V en m/s).

Entrada: ventana GFS de 3 horas (t-2, t-1, t), forma (3,17,13,4),
normalizada con (X - mu_x) / sd_x, y la hora UTC (0 a 23).
GFS_3km = gfs_a_3km(X): interpolación a la grilla 70x35 (función en train/experimentos_kaggle.ipynb).

models/stats.pt: mu_x, sd_x, corr_media (24,70,35,4), corr_sd (4,). Se calculan con toda la data de entrenamiento y sirven para las tres familias.

| Carpeta | Clase en el notebook | Semillas | Épocas |
|---|---|---|---|
| models/base | Net (la del starter) | 10 (s0 a s9) | 40 |
| models/residual | NetR(3) | 15 (res_s0 a s4 y res2_s0 a s9) | 25 |
| models/h | NetH(3) | 10 (h_s0 a s9) | 25 |

Para cargar: model = Clase(...); model.load_state_dict(torch.load(ruta)).
La definición de las clases y de gfs_a_3km está en train/experimentos_kaggle.ipynb.
Cada hora a predecir requiere pasar por las 35 redes; si hay que ir más rápido se pueden usar menos semillas (se pierde algo de precisión). No hemos medido el tiempo real de inferencia.
