# 🦙 Alpaka · Pronóstico agroclimático a 3 km (GAIA Lab)

**Alpaka** es un sistema de alerta temprana y soporte a la decisión para criadores ganaderos altoandinos (Áncash, Perú). Combina pronósticos meteorológicos globales GFS (~27 km) con un modelo de *downscaling* neuronal a **3 km** para anticipar heladas nocturnas, orientar el pastoreo diurno y evaluar el riesgo de propagación de quemas.

## 👥 Integrantes

* Yeremi Alexander Camacho Solis
* Gabriel Dimas Gordillo Rodríguez 
* Joseph Alí Huamanyauri Hernández
* Álvaro Rodrigo Ayon Chinga

## 🎥 Video de presentación

* **Enlace:** [https://youtu.be/E8-siMeDqGU](https://youtu.be/E8-siMeDqGU)

---

## 📋 Requisitos previos

* **Python 3.11 a 3.15** (las versiones fijadas en `requirements.txt` tienen instaladores para ese rango; con Python 3.10 no instalan). Para ver tu versión: `python --version`.
* **Git**
* Conexión a internet para descargar el pronóstico GFS en vivo desde Open-Meteo (la aplicación guarda caché local tras la primera ejecución).

---

## ⚙️ Instalación paso a paso

### 1. Clonar el repositorio

```bash
git clone https://github.com/alexandersoliscama-coder/GAIA-Lab.git
cd GAIA-Lab
```

### 2. Crear y activar el entorno virtual (`venv`)

**En Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Si PowerShell bloquea la ejecución de scripts, ejecuta primero `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` o usa CMD con `.venv\Scripts\activate.bat`).*

**En macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias

Con el entorno virtual activado:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Descargar el relieve de la competencia (`static.npz`)

La app solo necesita `static.npz` (relieve y coordenadas de la grilla). La data de la competencia no se puede redistribuir, así que se descarga de Kaggle:

1. Entra a la competencia en Kaggle con tu cuenta, acepta las reglas y abre la pestaña **Data**.
2. Descarga `static.npz` y muévelo a la carpeta **`data/`** del repositorio. Si prefieres *Download All*, se baja un `.zip`: muévelo a la carpeta del repositorio (`GAIA-Lab`) y extráelo con Python, que funciona igual en Windows, macOS y Linux:
   ```bash
   python -c "import zipfile; zipfile.ZipFile('hackathon-ia-pucp-2026.zip').extractall('data')"
   ```
3. Comprueba que el archivo quede en **`data/static.npz`**:
```text
GAIA-Lab/
├── data/
│   └── static.npz
└── models/
    ├── base/                  # 10 semillas (Net, semillas 42–51)
    ├── residual/              # 15 semillas (NetR, semillas 42–56)
    ├── h/                     # 10 semillas (NetH, semillas 57–66)
    ├── stats.pt               # Normalización y corrección horaria
    ├── chill_percentiles.npz  # Percentiles históricos locales de frío
    └── MODELOS.md             # Especificación técnica del ensamble
```
*(Los pesos y estadísticas del modelo en `models/` ya vienen incluidos en el repositorio).*

---

## 🚀 Ejecutar la aplicación

Desde la raíz del repositorio (`GAIA-Lab`) y con el entorno virtual activo:

```bash
streamlit run app/streamlit_app.py
```

La interfaz se abrirá automáticamente en tu navegador en `http://localhost:8501`.

---

## 📁 Estructura del proyecto

* `app/streamlit_app.py`: Interfaz web interactiva en Streamlit (tarjetas de decisión, comparación GFS vs. IA y mapas espaciales).
* `app/modelo_gaia.py`: Carga e inferencia del ensamble neuronal final (`0.25 × Base + 0.25 × Residual + 0.50 × NetH`, 35 redes en `float32`).
* `app/motor.py`: Lógica agroclimática, conexión con `modelo_gaia.py` y cálculo de umbrales (Senamhi-FAO, Nixon-Smith / FAO-56, Fosberg, ETCCDI y Pulgar Vidal).
* `app/gfs_forecast.py`: Descarga y construcción de ventanas temporales del pronóstico GFS desde Open-Meteo.
* `models/`: Pesos finales entrenados en `train/submission_notebook.ipynb` (Public Score **0.49197** en Kaggle): 10 modelos en `models/base/`, 15 en `models/residual/`, 10 en `models/h/`, estadísticas de normalización y corrección horaria (`stats.pt`), percentiles históricos locales (`chill_percentiles.npz`) y documentación en `models/MODELOS.md`.
* `train/`: Notebook de entrenamiento del ensamble (`submission_notebook.ipynb`) y verificación de paridad contra `submission.csv` (`verificar_paridad_app.py`).
* `data/`: Grilla estática topográfica (`static.npz`, descargada desde Kaggle).
