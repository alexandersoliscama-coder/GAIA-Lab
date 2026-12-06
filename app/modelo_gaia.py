"""modelo_gaia.py — modelo final de GAIA Lab (ensamble de 3 familias) listo para la app.

Uso desde app/motor.py (no hay que tocar streamlit_app.py):

    from modelo_gaia import cargar_modelos, predecir
    modelos = cargar_modelos()                      # una vez al iniciar (dentro de cargar_recursos)
    pred = predecir(Xw, times, modelos)             # dentro de predecir de motor.py

Entradas de predecir:
    Xw    : np.ndarray float32 (N, 3, 17, 13, 4) = ventanas [t-2, t-1, t] del GFS; canales [RH, T(K), U, V]
    times : N strings 'YYYYMMDDHH' en UTC (solo se usa la hora UTC)
Salida:
    np.ndarray float32 (N, 70, 35, 4), canales [RH (%), T (K), U (m/s), V (m/s)]

Método: pred = GFS_3km(t) + corrección_media[hora] + salida_red * corr_sd, promediando las semillas de cada
familia y mezclando 0.25 base + 0.25 residual + 0.50 NetH (la mezcla del mejor envío, Public Score 0.49197).
Pesos: models/{base,residual,h}/*.pt (solo state_dict) y normalización: models/stats.pt
(mu_x, sd_x, corr_media (24,70,35,4), corr_sd (4,)).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PESOS_MEZCLA = {'base': 0.25, 'residual': 0.25, 'h': 0.50}
_RAIZ = Path(__file__).resolve().parent.parent      # raíz del repo (app/ está dentro)


# ---------------------------------------------------------------- arquitecturas (idénticas a las del entrenamiento)
class Net(nn.Module):
    """Familia BASE (la red del starter): 3 horas x 4 variables + sin/cos de la hora = 14 canales."""
    def __init__(self, grid, dem, w=64):
        super().__init__()
        self.register_buffer('grid', grid, persistent=False)
        self.register_buffer('dem', dem, persistent=False)
        self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, 4, 1))

    def forward(self, x, h):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.dem.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


class NetL(nn.Module):
    def __init__(self, grid, dem, L, w=64, extra=0):
        super().__init__()
        self.L = L
        self.register_buffer('grid', grid, persistent=False)
        self.register_buffer('dem', dem, persistent=False)
        self.enc = nn.Sequential(nn.Conv2d(4 * L + 2, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(nn.Conv2d(w + 9 + extra, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))

    def forward(self, x, h):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 4 * self.L, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(B, -1, -1, -1), align_corners=True)
        parts = [f, self.dem.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)]
        return self.dec(torch.cat(parts, 1)).permute(0, 2, 3, 1)


class ResB(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.n1 = nn.GroupNorm(8, w); self.c1 = nn.Conv2d(w, w, 3, padding=d, dilation=d)
        self.n2 = nn.GroupNorm(8, w); self.c2 = nn.Conv2d(w, w, 3, padding=1)

    def forward(self, x):
        y = self.c1(F.gelu(self.n1(x)))
        y = self.c2(F.gelu(self.n2(y)))
        return x + y


class NetR(NetL):
    """Familia RESIDUAL: decoder con 3 bloques residuales dilatados (1, 2, 4)."""
    def __init__(self, grid, dem, L, w=64, extra=0):
        super().__init__(grid, dem, L, w, extra)
        last = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        self.dec = nn.Sequential(nn.Conv2d(w + 9 + extra, w, 3, padding=1),
                                 ResB(w, 1), ResB(w, 2), ResB(w, 4),
                                 nn.GroupNorm(8, w), nn.GELU(), last)


class NetH(NetR):
    """Familia H: NetR + 3 armónicos de la hora del día."""
    def __init__(self, grid, dem, L, w=64, extra=0, K=3):
        super().__init__(grid, dem, L, w, extra)
        self.K = K
        self.enc = nn.Sequential(nn.Conv2d(4 * L + 2 * K, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())

    def forward(self, x, h):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 4 * self.L, 17, 13)
        hs = []
        for k in range(1, self.K + 1):
            ang = 2 * np.pi * k * h / 24
            hs += [torch.sin(ang), torch.cos(ang)]
        hh = torch.stack(hs, 1)[..., None, None].expand(B, 2 * self.K, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(B, -1, -1, -1), align_corners=True)
        parts = [f, self.dem.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)]
        return self.dec(torch.cat(parts, 1)).permute(0, 2, 3, 1)


def _crear(familia, grid, dem):
    if familia == 'base':
        return Net(grid, dem)
    if familia == 'residual':
        return NetR(grid, dem, 3)
    if familia == 'h':
        return NetH(grid, dem, 3)
    raise ValueError(familia)


# ---------------------------------------------------------------- carga
def cargar_modelos(ruta_modelos=None, ruta_static=None, ruta_stats=None, dev=None):
    """Carga una sola vez las redes (~38 MB), la normalización y las grillas. Devuelve el dict `modelos`."""
    ruta_modelos = Path(ruta_modelos) if ruta_modelos else _RAIZ / 'models'
    ruta_static = Path(ruta_static) if ruta_static else _RAIZ / 'data' / 'static.npz'
    ruta_stats = Path(ruta_stats) if ruta_stats else ruta_modelos / 'stats.pt'
    dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')

    st = np.load(ruta_static)
    glat, glon, wlat, wlon, dem = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons'], st['dem']
    LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')                       # WRF: fila 0 = sur
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1                     # GFS: fila 0 = norte
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)          # (1, 70, 35, 2)
    dem_t = torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32, device=dev)[None, None]

    s = torch.load(ruta_stats, map_location='cpu', weights_only=True)
    stats = {
        'mu_x': s['mu_x'].float().to(dev),                                  # (4,)
        'sd_x': s['sd_x'].float().to(dev),                                  # (4,)
        'cm': s['corr_media'].float().to(dev),                              # (24, 70, 35, 4)
        'sd': s['corr_sd'].float().to(dev),                                 # (4,)
    }
    assert stats['cm'].shape == (24, 70, 35, 4), f"corr_media con forma {tuple(stats['cm'].shape)}"

    familias = {}
    for fam in PESOS_MEZCLA:
        archivos = sorted(glob.glob(str(ruta_modelos / fam / '*.pt')))
        if not archivos:
            raise FileNotFoundError(f'No hay pesos .pt en {ruta_modelos / fam}')
        redes = []
        for a in archivos:
            red = _crear(fam, grid, dem_t).to(dev)
            red.load_state_dict(torch.load(a, map_location=dev, weights_only=True))
            redes.append(red.eval())
        familias[fam] = redes
    return {'dev': dev, 'grid': grid, 'stats': stats, 'familias': familias, 'pesos': dict(PESOS_MEZCLA)}


def resumen(modelos):
    return {fam: len(r) for fam, r in modelos['familias'].items()}


# ---------------------------------------------------------------- predicción
def predecir(Xw, times, modelos, bs=8):
    """Ver el docstring del módulo. Evalúa todo el lote vectorizado, en bloques de `bs` horas (8 mantiene la RAM baja: ~630 MB pico con torch cargado)."""
    Xw = np.asarray(Xw, dtype=np.float32)
    if Xw.ndim != 5 or Xw.shape[1:] != (3, 17, 13, 4):
        raise ValueError(f'Xw debe tener forma (N, 3, 17, 13, 4); llegó {Xw.shape}')
    N = len(Xw)
    horas = np.array([int(str(t)[-2:]) for t in times], dtype=np.int64)
    if len(horas) != N:
        raise ValueError(f'times tiene {len(horas)} elementos y Xw tiene {N}')
    if not ((horas >= 0) & (horas <= 23)).all():
        raise ValueError('Hora UTC fuera de 0-23 en times')
    if not np.isfinite(Xw).all():
        raise ValueError('Xw tiene NaN o infinitos')

    dev, st, grid = modelos['dev'], modelos['stats'], modelos['grid']
    salida = np.empty((N, 70, 35, 4), np.float32)
    with torch.inference_mode():
        for s in range(0, N, bs):
            xb = torch.from_numpy(Xw[s:s + bs]).to(dev)
            hb = torch.from_numpy(horas[s:s + bs]).to(dev)
            B = len(xb)
            # GFS (hora t) interpolado en bilineal a la grilla de 3 km
            g = F.grid_sample(xb[:, 2].permute(0, 3, 1, 2), grid.expand(B, -1, -1, -1), align_corners=True).permute(0, 2, 3, 1)
            base = g + st['cm'][hb]                                         # GFS_3km + corrección media por hora
            xn = (xb - st['mu_x']) / st['sd_x']
            hf = hb.float()
            acc = torch.zeros_like(base)
            for fam, redes in modelos['familias'].items():
                m = sum(r(xn, hf) for r in redes) / len(redes)               # promedio de semillas
                acc = acc + modelos['pesos'][fam] * (base + m * st['sd'])
            salida[s:s + bs] = acc.cpu().numpy()
    if not np.isfinite(salida).all():
        raise RuntimeError('La predicción contiene NaN o infinitos')
    return salida
