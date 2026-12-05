# Reporte del producto · [Nombre del equipo]

> **Plantilla.** Copia este archivo a la raíz del repositorio de tu equipo y responde cada sección. Sé breve y concreto: 1 a 2 párrafos por pregunta, con números donde puedas. El jurado lo lee durante la preselección.

**Integrantes:** [Nombre 1], [Nombre 2], [Nombre 3], [Nombre 4]
**Producto:** [link al aplicativo o "se ejecuta en local, ver README"]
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

¿Quién es tu usuario concreto (agricultor, guía de montaña, municipalidad…)? ¿Qué decisión/accion/etc toma hoy sin buena información y qué decide/toma/etc distinto con tu producto?

## 3. ¿Cuál es la propuesta de valor del producto?

En una o dos frases: qué gana el usuario al usar tu producto. Si puedes, cuantifícalo (tiempo, dinero, riesgo evitado, alcance).

## 4. ¿Por qué tu producto es diferente a algo usual?

¿Qué lo distingue de una app de clima común o de un mapa con el pronóstico? ¿Qué hace que el usuario lo prefiera?

## 5. ¿Cómo usa el producto la salida de tu modelo?

Explica el flujo de punta a punta: de dónde sale el GFS, cómo pasa por tu modelo y qué hace el producto con los mapas de 3 km. Si agregaste otras herramientas alrededor (LLM, traducción, alertas, otras fuentes de datos), di qué aporta cada una.

## 6. Limitaciones y próximos pasos

¿Dónde falla o es menos confiable tu modelo o tu producto (zonas, variables, horas)? ¿Que podrías agregarle al producto? ¿Qué harían con más tiempo?
