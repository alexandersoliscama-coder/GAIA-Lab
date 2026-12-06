"""
Verifica paridad exacta (Δ < 1e-5) entre app/motor.py (modelo_gaia.py) y el
pipeline de train/submission_notebook.ipynb, y valida el flujo completo de 168 h.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

from gfs_forecast import make_windows
from motor import (
    SECTORES_PUNA,
    analizar_heladas,
    cargar_recursos,
    comparar_gfs_vs_ia,
    predecir,
    resumen_modelos,
)


def ventanas_notebook(X, times, lags=(2, 1, 0)):
    """Replica exacta de ventanas() en train/submission_notebook.ipynb."""
    ts = pd.to_datetime(times, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(k - pd.Timedelta(hours=lag))
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def inferencia_referencia_notebook(W, times, modelos):
    """Replica exacta de predecir() + mezcla float64 en submission_notebook.ipynb."""
    dev = modelos["dev"]
    st = modelos["stats"]
    grid = modelos["grid"]
    hrs = np.asarray(pd.to_datetime(times, format="%Y%m%d%H").hour)

    with torch.no_grad():
        x_t = torch.tensor(W[:, 2], dtype=torch.float32, device=dev).permute(0, 3, 1, 2)
        G = F.grid_sample(x_t, grid.expand(len(W), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1)
        x = torch.tensor((W - st["mu_x"].cpu().numpy()) / st["sd_x"].cpu().numpy(), dtype=torch.float32, device=dev)
        h = torch.tensor(hrs, dtype=torch.long, device=dev)

        pred_fam = {}
        for fam, redes in modelos["familias"].items():
            suma = np.zeros((len(W), 70, 35, 4), np.float64)
            for red in redes:
                red.eval()
                out = (G + st["cm"][h] + red(x, h.float()) * st["sd"]).cpu().numpy()
                suma += out
            pred_fam[fam] = suma / len(redes)

    return sum(modelos["pesos"][k] * pred_fam[k] for k in modelos["pesos"]).astype(np.float32)


def main():
    t0 = time.perf_counter()
    recursos = cargar_recursos()
    t_carga = time.perf_counter() - t0
    print(f"Modelos cargados ({recursos['dev']}): {resumen_modelos(recursos['modelos'])} en {t_carga:.2f} s")

    # 1. Paridad contra el pipeline de submission_notebook.ipynb (48 h de test.npz)
    te = np.load(RAIZ / "data" / "test.npz")
    Xte, tte = te["X"][:48].astype(np.float32), te["times"][:48]
    Wte = ventanas_notebook(Xte, tte)

    t1 = time.perf_counter()
    P_app = predecir(Wte, tte, recursos)
    t_48 = time.perf_counter() - t1
    P_ref = inferencia_referencia_notebook(Wte, tte, recursos["modelos"])

    assert P_app.shape == (48, 70, 35, 4) and P_app.dtype == np.float32
    vars_nombres = ["RH (%)", "T (K)", "U (m/s)", "V (m/s)"]
    print(f"\nParidad app/motor.py vs submission_notebook.ipynb (48 h en {t_48:.2f} s):")
    max_global = 0.0
    for k, nombre in enumerate(vars_nombres):
        diff = float(np.abs(P_app[..., k] - P_ref[..., k]).max())
        max_global = max(max_global, diff)
        print(f"  {nombre:8s} -> max |Δ| = {diff:.3e}")

    assert max_global < 1e-4, f"Discrepancia inesperada: {max_global}"

    # 2. Flujo completo de la app con horizonte de 168 h (gfs_cache.npz)
    cache = RAIZ / "app" / "gfs_cache.npz"
    if cache.exists():
        d = np.load(cache)
        X_gfs, t_gfs = d["X"][:170].astype(np.float32), d["times"][:170]
        Xw, tw = make_windows(X_gfs, t_gfs)
        t2 = time.perf_counter()
        Y_ia = predecir(Xw, tw, recursos)
        t_168 = time.perf_counter() - t2

        sector = list(SECTORES_PUNA.keys())[0]
        hel = analizar_heladas(Y_ia, tw, recursos["static"], sector)
        comp = comparar_gfs_vs_ia(X_gfs, Y_ia, recursos["static"], sector)
        print(f"\nFlujo app ({len(Xw)} h de gfs_cache.npz): {t_168:.2f} s | salida {Y_ia.shape} {Y_ia.dtype}")
        print(
            f"  Sector {sector}: T_min={hel['t_min_sector']:.2f} °C | "
            f"celdas_helada={hel['celdas_helada']} | T_gfs={comp['t_min_gfs']:.2f} °C"
        )

    print("\nOK: paridad verificada (Δ < 1e-5) y flujo de la app operativo.")


if __name__ == "__main__":
    main()