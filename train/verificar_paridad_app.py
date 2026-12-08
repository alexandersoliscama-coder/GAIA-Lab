"""
Prueba oficial de paridad (? ? 0) entre app/motor.py (modelo_gaia.py) y
el submission.csv de la corrida final (Public Score 0.49197).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

from motor import cargar_recursos, predecir
from modelo_gaia import resumen as resumen_modelos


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


def main():
    t0 = time.perf_counter()
    recursos = cargar_recursos()
    t_carga = time.perf_counter() - t0
    print(f"Modelos cargados ({recursos['dev']}): {resumen_modelos(recursos['modelos'])} en {t_carga:.2f} s")

    te = np.load(RAIZ / "data" / "test.npz")
    Xte = te["X"].astype(np.float32)
    tte = [t.decode() if isinstance(t, (bytes, np.bytes_)) else str(t).strip() for t in te["times"]]
    Wte = ventanas_notebook(Xte, tte)

    t1 = time.perf_counter()
    P = predecir(Wte, tte, recursos)
    t_inf = time.perf_counter() - t1
    assert P.shape == (len(Xte), 70, 35, 4) and P.dtype == np.float32

    ruta_sub = RAIZ / "train" / "submission.csv"
    sub = pd.read_csv(ruta_sub)
    assert len(sub) == 646800, f"Filas inesperadas en {ruta_sub}: {len(sub)}"

    pos = {t: i for i, t in enumerate(tte)}
    parts = sub["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).astype(int).values
    r = parts[1].astype(int).values
    c = parts[2].astype(int).values

    vars_sub = ["RH", "T", "U", "V"]
    print(f"\nParidad vs submission.csv ({len(sub):,} filas | {len(Xte)} h en {t_inf:.2f} s):")
    print("-" * 78)
    print(f"{'Variable':<10} {'max |?| raw':>14} {'MAE raw':>14} {'max |?| round(3)':>18} {'Exactas (3 dec.)':>18}")
    print("-" * 78)

    max_diff_round = 0.0
    for k, v in enumerate(vars_sub):
        pred_col = P[ti, r, c, k].astype(np.float64)
        sub_col = sub[v].values.astype(np.float64)
        diff_raw = np.abs(pred_col - sub_col)
        diff_round = np.abs(np.round(pred_col, 3) - sub_col)
        pct_exact = 100.0 * np.mean(diff_round <= 1e-6)
        max_diff_round = max(max_diff_round, float(diff_round.max()))
        print(
            f"{v:<10} {diff_raw.max():>14.3e} {diff_raw.mean():>14.3e} "
            f"{diff_round.max():>18.3e} {pct_exact:>17.3f}%"
        )
    print("-" * 78)

    assert max_diff_round <= 1e-3 + 1e-6, f"Discrepancia mayor al redondeo CSV: {max_diff_round}"
    print("\nOK: paridad verificada (? ? 0, diferencia acotada al redondeo .round(3) del CSV).")


if __name__ == "__main__":
    main()
