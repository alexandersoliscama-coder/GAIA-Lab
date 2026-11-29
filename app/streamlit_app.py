"""
Interfaz de Alpaka para celular y escritorio.
Solo invoca las funciones lógicas definidas en app/motor.py.
"""
import csv
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from gfs_forecast import make_windows
from motor import (
    SECTORES_PUNA,
    analizar_heladas,
    cargar_recursos,
    comparar_gfs_vs_ia,
    crear_figura_mapa,
    evaluar_cobertizo_sector,
    evaluar_riesgo_quema_sector,
    obtener_gfs_seguro,
    obtener_precipitacion_sectores,
    planificar_semana_pastoreo,
    predecir,
    recomendar_pastoreo_sector,
)

APP_NAME = "Alpaka"
TEAM_NAME = "GAIA LAB"

# 1) SIEMPRE debe ser la primera llamada de Streamlit
st.set_page_config(
    page_title=f"{APP_NAME} · {TEAM_NAME}",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 2) CSS para estilo móvil, paleta crema/verde y tarjetas
CSS = """
<style>
    .block-container {
        max-width: 480px !important;
        padding-top: 1rem !important;
        padding-bottom: 2.5rem !important;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    @media (min-width: 960px) {
        .block-container {
            max-width: 1240px !important;
            padding-inline: 2.5rem !important;
        }
        .gp-decisions {
            display: grid;
            grid-template-columns: minmax(0, 1.65fr) minmax(0, 1fr);
            grid-template-areas:
                "pastoreo cobertizo"
                "pastoreo quema";
            gap: 1rem;
            align-items: start;
        }
        .gp-decisions .gp-card { margin-bottom: 0; }
        .gp-card-cobertizo { grid-area: cobertizo; }
        .gp-card-pastoreo { grid-area: pastoreo; align-self: stretch; }
        .gp-card-quema { grid-area: quema; }
        .gp-card-pastoreo .gp-decision { font-size: 1.6rem; }
        .gp-week {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
        }
        .gp-week .gp-day-row { margin-bottom: 0; }
    }
    .gp-banner {
        background: #135B2B;
        color: #FAF7F0;
        padding: 1rem 1.15rem;
        border-radius: 16px;
        margin-bottom: 0.9rem;
    }
    .gp-banner h1 {
        font-size: 1.35rem;
        margin: 0;
        color: #FAF7F0;
        line-height: 1.2;
    }
    .gp-banner p {
        font-size: 0.9rem;
        margin: 0.25rem 0 0 0;
        color: #FAF7F0;
    }
    .gp-credit {
        display: block;
        margin-top: 0.45rem;
        color: #DCE9DF;
        font-size: 0.76rem;
    }
    .gp-warn {
        background: #FCD262;
        color: #2B2100;
        padding: 0.65rem 0.9rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.9rem;
    }
    .gp-card {
        background: #FAF7F0;
        border: 1px solid #D5CEBE;
        border-radius: 14px;
        padding: 1rem 1.05rem;
        margin-bottom: 0.9rem;
    }
    .gp-card-pastoreo {
        border-top: 4px solid #135B2B;
    }
    .gp-card-title {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #5C574B;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .gp-decision {
        font-size: 1.18rem;
        font-weight: 700;
        color: #1C1C1C;
        margin: 0.2rem 0 0.45rem 0;
        line-height: 1.25;
    }
    .gp-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
    }
    .gp-pill-rojo { background: #D93829; color: #FFFFFF; }
    .gp-pill-ambar { background: #E89B1E; color: #1C1C1C; }
    .gp-pill-verde { background: #1E7E43; color: #FFFFFF; }
    .gp-meta {
        font-size: 0.88rem;
        color: #3D3A33;
        margin: 0.2rem 0;
    }
    .gp-zones {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.55rem;
        margin-top: 0.65rem;
    }
    .gp-zone-box {
        background: #EFE9D8;
        border-radius: 10px;
        padding: 0.65rem;
        font-size: 0.82rem;
    }
    .gp-zone-recomendada {
        outline: 2px solid #487D54;
        outline-offset: -2px;
    }
    .gp-zone-tag {
        display: block;
        margin-bottom: 0.35rem;
        color: #135B2B;
        font-weight: 700;
    }
    .gp-zone-box strong {
        display: block;
        margin-bottom: 0.2rem;
        color: #135B2B;
    }
    .gp-day-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #FAF7F0;
        border: 1px solid #D5CEBE;
        border-radius: 12px;
        padding: 0.7rem 0.95rem;
        margin-bottom: 0.5rem;
        font-size: 0.92rem;
    }
    .gp-day-cold {
        background: #FDECEB;
        border-color: #E39B95;
    }
    div.stButton > button[kind="primary"] {
        background-color: #135B2B;
        border-color: #135B2B;
        border-radius: 12px;
        padding: 0.6rem 1rem;
        font-weight: 600;
    }
    div.stButton > button[kind="secondary"] {
        border-radius: 12px;
        border-color: #C7BFA9;
        background-color: #FAF7F0;
    }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# 3) Diccionario bilingüe base (revisar traducción Quechua Áncash con hablantes locales)
TEXTOS = {
    "es": {
        "subtitulo": "Pronóstico para cuidar el ganado",
        "sector": "Sector",
        "aviso_cache": "Mostrando datos de respaldo local (sin conexión en vivo).",
        "t1_etiqueta": "1. Cobertizo esta noche",
        "t1_rojo": "Usa el cobertizo esta noche",
        "t1_ambar": "Prepárate para usar el cobertizo",
        "t1_verde": "No hace falta usar cobertizo",
        "pill_frio_rojo": "Alerta por frío",
        "pill_frio_ambar": "Precaución por frío",
        "pill_frio_verde": "Noche sin helada",
        "t2_etiqueta": "2. Dónde pastorear",
        "zona_alta": "Pampa alta",
        "zona_baja": "Quebrada baja",
        "sin_zona": "Sin datos en este rango",
        "ver_porque": "Ver por qué (IA 3 km vs. GFS 27 km)",
        "t3_etiqueta": "3. Riesgo de quema (13:00)",
        "t3_evitar": "Evita quemar hoy",
        "t3_precaucion": "Quema solo con precaución",
        "t3_seguro": "Condiciones bajas de riesgo",
        "btn_7d": "Ver próximos 7 días y mapa >",
        "btn_comprobar": "Comprobar pronóstico anterior",
        "btn_volver": "< Volver a decisiones",
        "titulo_7d": "Próximos días y mapa",
        "titulo_comprobar": "Comprobar pronóstico anterior",
        "pregunta_comprobar": "¿Viste escarcha o hielo en la madrugada?",
        "opt_si": "Sí, vi escarcha o hielo",
        "opt_no": "No, estuve allí y no vi",
        "opt_nose": "No pude comprobarlo",
        "btn_guardar": "Guardar observación",
        "guardado_ok": "Observación guardada para comparar el pronóstico con lo que pasó.",
        "mapa_titulo": "Mapa de temperatura mínima (3 km)",
    },
    "qu": {
        "subtitulo": "Uywakuna qawananpaq yuyaykuna · 3 km",
        "sector": "Llaqta / Sector",
        "aviso_cache": "Ñawpaq waqaychasqa datokunata rikuchkan (mana internetwan).",
        "t1_etiqueta": "1. Kancha kay paqas",
        "t1_rojo": "Kanchaman uywata yaykuchiy kay paqas",
        "t1_ambar": "Kanchata alistay kay paqas",
        "t1_verde": "Manam kanchaqa necesitakunchu",
        "pill_frio_rojo": "Sinchi chiri / Qasa",
        "pill_frio_ambar": "Chiri kanman",
        "pill_frio_verde": "Mana qasa",
        "t2_etiqueta": "2. Maypi michina",
        "zona_alta": "Hanaq pampa",
        "zona_baja": "Ura wayqu",
        "sin_zona": "Mana dato kanchu",
        "ver_porque": "Imarayku (IA 3 km vs. GFS 27 km)",
        "t3_etiqueta": "3. Rupachiy riesgo (13:00)",
        "t3_evitar": "Ama rupachiychu kanan punchaw",
        "t3_precaucion": "Allinta qawaspa rupachiy",
        "t3_seguro": "Pisi riesgo rupachiypaq",
        "btn_7d": "Qatiq 7 punchawkuna y mapa >",
        "btn_comprobar": "Ñawpaq pronósticota qaway",
        "btn_volver": "< Kutiy yuyaykunaman",
        "titulo_7d": "Qatiq punchawkuna y mapa",
        "titulo_comprobar": "Ñawpaq pronósticota qaway",
        "pregunta_comprobar": "¿Paqarin qasata o chullunkuta rikurqankichu?",
        "opt_si": "Awmi, qasata rikurqani",
        "opt_no": "Manam, chaypi karqani, mana karqanchu",
        "opt_nose": "Manam qawayta atirqanichu",
        "btn_guardar": "Waqaychay",
        "guardado_ok": "Waqaychasqa. ¡Yuspagarasunki!",
        "mapa_titulo": "Chiri mapa (3 km)",
    },
}


@st.cache_resource
def obtener_modelo_en_cache():
    return cargar_recursos()


def clasificar_nivel(texto: str) -> str:
    s = (texto or "").upper()
    if "ROJO" in s or "ALTO" in s or "CRÍT" in s or "CRIT" in s:
        return "rojo"
    if "AMBAR" in s or "ÁMBAR" in s or "MODERAD" in s or "MEDIO" in s:
        return "ambar"
    return "verde"


def ejecutar_calculo(recursos, sector, horas, f_ini, f_fin, alt_min, alt_max, mae_nocturno, fecha_semana):
    # La última noche de la vista semanal termina a las 07:00 del día siguiente.
    horas_gfs = horas + 32 if horas == 168 else horas or 48
    X, times, fuente = obtener_gfs_seguro(
        forecast_hours=horas_gfs,
        start_date=str(f_ini) if f_ini else None,
        end_date=str(f_fin) if f_fin else None,
    )
    precip_dict = obtener_precipitacion_sectores(forecast_hours=horas or 48)
    precip_sector = precip_dict.get(sector)

    Xw, times_w = make_windows(X, times)
    Y = predecir(Xw, times_w, recursos)
    semana = planificar_semana_pastoreo(
        Y, times_w, recursos["static"], sector, fecha_semana, alt_min=alt_min, alt_max=alt_max,
    )
    if horas == 168:
        # Mantener el horizonte elegido en las tarjetas, la curva y el mapa.
        limite = horas + 2  # Dos horas pasadas para las ventanas de entrada.
        X, Y, times_w = X[:limite], Y[:limite], times_w[:limite]

    res_heladas = analizar_heladas(Y, times_w, recursos["static"], alt_min=alt_min, alt_max=alt_max)
    dec1 = evaluar_cobertizo_sector(
        Y,
        times_w,
        recursos["static"],
        sector,
        alt_min=alt_min,
        alt_max=alt_max,
        mae_nocturno=mae_nocturno,
        precip_serie_utc=precip_sector,
        chill_pct=recursos.get("chill_pct"),
    )
    dec2 = recomendar_pastoreo_sector(Y, times_w, recursos["static"], sector, alt_min=alt_min, alt_max=alt_max)
    dec3 = evaluar_riesgo_quema_sector(
        Y,
        times_w,
        recursos["static"],
        sector,
        alt_min=alt_min,
        alt_max=alt_max,
        precip_serie_utc=precip_sector,
    )
    comp = comparar_gfs_vs_ia(X, Y, times_w, recursos["static"], sector, alt_min=alt_min, alt_max=alt_max)

    return {
        "fuente": fuente,
        "res_heladas": res_heladas,
        "dec1": dec1,
        "dec2": dec2,
        "dec3": dec3,
        "comp": comp,
        "semana": semana,
    }


def guardar_observacion(sector: str, fecha_pron: str, tmin_pron: float, respuesta: str):
    ruta = APP.parent / "data" / "observaciones_campo.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    existe = ruta.exists()
    with ruta.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not existe:
            writer.writerow(["timestamp_lima", "sector", "ventana_noche", "tmin_pron_c", "observacion"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), sector, fecha_pron, f"{tmin_pron:.1f}", respuesta])


def mostrar_mapa(res_heladas, recursos, titulo_tarjeta: str):
    st.markdown(
        f"""
        <div class="gp-card" style="padding-bottom: 0.4rem;">
            <div class="gp-card-title">🗺️ {titulo_tarjeta}</div>
            <div class="gp-meta">{res_heladas["periodo_lima"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    fig = crear_figura_mapa(
        res_heladas["tmin"],
        res_heladas["helada"],
        recursos["static"],
        f"Mínima a 3 km · {res_heladas['periodo_lima']}",
    )
    st.pyplot(fig)
    plt.close(fig)


# Estado de navegación e idioma
st.session_state.setdefault("vista", "decisiones")
st.session_state.setdefault("idioma", "es")

recursos = obtener_modelo_en_cache()
t = TEXTOS[st.session_state["idioma"]]

# Encabezado superior estilo móvil
st.markdown(
    f"""
    <div class="gp-banner">
        <h1>{APP_NAME}</h1>
        <p>{t["subtitulo"]}</p>
        <small class="gp-credit">Desarrollado por {TEAM_NAME}</small>
    </div>
    """,
    unsafe_allow_html=True,
)

# Barra compacta de sector e idioma
col_sec, col_lang = st.columns([3, 2])
with col_sec:
    sector = st.selectbox(t["sector"], options=list(SECTORES_PUNA.keys()), label_visibility="collapsed")
with col_lang:
    idioma_sel = st.radio(
        "Idioma",
        options=["es", "qu"],
        format_func=lambda x: "Español" if x == "es" else "Quechua",
        horizontal=True,
        label_visibility="collapsed",
        index=0 if st.session_state["idioma"] == "es" else 1,
    )
    if idioma_sel != st.session_state["idioma"]:
        st.session_state["idioma"] = idioma_sel
        st.rerun()

if st.session_state["idioma"] == "qu":
    st.caption("Quechua · Traducción preliminar")

# Parámetros técnicos guardados en desplegable discreto
with st.expander("Ajustes técnicos (horizonte, histórico, altitud, MAE)"):
    modo = st.radio("Fuente temporal", ["Pronóstico actual", "Fechas pasadas (histórico)"], horizontal=True)
    if modo == "Pronóstico actual":
        horas = st.selectbox(
            "Horizonte de pronóstico",
            options=[48, 72, 168],
            index=2,
            format_func=lambda h: f"{h} horas ({h // 24} días)",
        )
        f_ini, f_fin = None, None
    else:
        horas = None
        hoy = date.today()
        f_ini = st.date_input("Desde", value=hoy - timedelta(days=5), max_value=hoy - timedelta(days=1))
        f_fin = st.date_input("Hasta", value=hoy - timedelta(days=3), min_value=f_ini, max_value=hoy - timedelta(days=1))

    c_a1, c_a2 = st.columns(2)
    alt_min = c_a1.number_input("Altura mín. (m)", 2500, 5000, 3800, 100)
    alt_max = c_a2.number_input("Altura máx. (m)", 3000, 5800, 4800, 100)
    mae_nocturno = st.number_input("MAE nocturno (°C)", 0.0, 6.0, 0.0, 0.1)

# Ejecuta solo cuando cambian parámetros (así navegar entre pantallas es instantáneo)
hoy_lima = datetime.now(timezone(timedelta(hours=-5))).date()
fecha_semana = f_ini or hoy_lima + timedelta(days=1)
clave_params = (sector, modo, horas, str(f_ini), str(f_fin), alt_min, alt_max, mae_nocturno, fecha_semana)
if st.session_state.get("ultima_clave") != clave_params:
    with st.spinner("Calculando pronóstico a 3 km..."):
        st.session_state["resultado"] = ejecutar_calculo(
            recursos, sector, horas, f_ini, f_fin, alt_min, alt_max, mae_nocturno, fecha_semana
        )
        st.session_state["ultima_clave"] = clave_params

res = st.session_state["resultado"]
dec1, dec2, dec3 = res["dec1"], res["dec2"], res["dec3"]
comp, res_heladas = res["comp"], res["res_heladas"]
fechas = comp["fechas_lima"]
periodo = f"{fechas.min():%d/%m/%Y %H:%M} a {fechas.max():%d/%m/%Y %H:%M}"
etiqueta_periodo = "Pronóstico" if modo == "Pronóstico actual" else "Consulta histórica"
st.caption(f"{etiqueta_periodo} · {periodo} (hora de Lima)")

# Aviso amarillo si viene de respaldo/caché
if "cache" in res["fuente"].lower() or "respaldo" in res["fuente"].lower():
    st.markdown(f'<div class="gp-warn">⚠️ {t["aviso_cache"]}</div>', unsafe_allow_html=True)

# ==================== VISTA 1: DECISIONES ====================
if st.session_state["vista"] == "decisiones":
    # Tarjeta 1: Cobertizo
    niv1 = clasificar_nivel(dec1["semaforo"])
    titulo1 = t[f"t1_{niv1}"]
    pill1 = t[f"pill_frio_{niv1}"]
    lluvia_html = (
        f'<div class="gp-meta">🌧️ Lluvia 24 h: <b>{dec1["lluvia_24h_max"]:.1f} mm</b> (agrava el frío)</div>'
        if dec1["lluvia_24h_max"] >= 1.0
        else ""
    )
    cobertizo_html = f"""
<div class="gp-card gp-card-cobertizo">
    <div class="gp-card-title">{t["t1_etiqueta"]}</div>
    <span class="gp-pill gp-pill-{niv1}">{pill1}</span>
    <div class="gp-decision">{titulo1}</div>
    <div class="gp-meta">🌡️ Mínima esperada: <b>{dec1["tmin_noche"]:.1f} °C</b> a las <b>{dec1["hora_critica"]}</b></div>
    <div class="gp-meta">📍 {dec1["altitud_m"]:.0f} m · {dec1["ventana_noche"]}</div>
    {lluvia_html}
</div>
"""

    # Tarjeta 2: Pastoreo
    zona_elegida = dec2.get("zona_recomendada")
    titulo_pastoreo = dec2["decision"]
    if zona_elegida and st.session_state["idioma"] == "es":
        titulo_pastoreo = f"Pastorea en {t[zona_elegida]}"

    def _bloque_zona(clave, zona):
        titulo_zona = t[clave]
        if zona is None:
            return f'<div class="gp-zone-box"><strong>{titulo_zona}</strong>{t["sin_zona"]}</div>'
        helada = "Sí" if zona["helada_madrugada"] else "No"
        recomendada = clave == zona_elegida
        clase = "gp-zone-recomendada" if recomendada else ""
        marca = '<span class="gp-zone-tag">Recomendada</span>' if recomendada else ""
        return (
            f'<div class="gp-zone-box {clase}">'
            f'<strong>{titulo_zona} ({zona["altura_m"]:.0f} m)</strong>'
            f'{marca}'
            f'Mínima de madrugada: <b>{zona["tmin_madrugada"]:.1f} °C</b><br>'
            f'Promedio durante el día: {zona["tmedia_dia"]:.1f} °C<br>'
            f'Helada prevista: {helada}'
            f'</div>'
        )

    zonas_html = ""
    if "zona_alta" in dec2 and "zona_baja" in dec2:
        zonas_html = (
            '<div class="gp-zones">'
            + _bloque_zona("zona_alta", dec2["zona_alta"])
            + _bloque_zona("zona_baja", dec2["zona_baja"])
            + "</div>"
        )

    pastoreo_html = f"""
<div class="gp-card gp-card-pastoreo">
    <div class="gp-card-title">{t["t2_etiqueta"]}</div>
    <div class="gp-decision">{titulo_pastoreo}</div>
    <div class="gp-meta">📍 Zona recomendada a {dec2["alt_sugerida"]:.0f} m</div>
    <div class="gp-meta">{dec2["motivo"]}</div>
    {zonas_html}
</div>
"""

    # Tarjeta 3: Riesgo de quema
    niv3 = clasificar_nivel(dec3["nivel"])
    titulo3 = t["t3_evitar"] if niv3 == "rojo" else (t["t3_precaucion"] if niv3 == "ambar" else t["t3_seguro"])
    viento_kmh = dec3["v_13"] * 3.6
    quema_html = f"""
<div class="gp-card gp-card-quema">
    <div class="gp-card-title">{t["t3_etiqueta"]}</div>
    <span class="gp-pill gp-pill-{niv3}">{dec3["nivel"]}</span>
    <div class="gp-decision">{titulo3}</div>
    <div class="gp-meta">💧 Humedad: <b>{dec3["hr_13"]:.0f}%</b> · 💨 Viento: <b>{viento_kmh:.0f} km/h</b></div>
    <div class="gp-meta">☀️ {dec3["dias_secos"]} días secos · Evaluado {dec3["hora_eval"]}</div>
</div>
"""

    tarjetas = "".join(tarjeta.strip() for tarjeta in (cobertizo_html, pastoreo_html, quema_html))
    st.markdown(f'<div class="gp-decisions">{tarjetas}</div>', unsafe_allow_html=True)

    if st.button(t["btn_7d"], type="primary", use_container_width=True):
        st.session_state["vista"] = "pronostico_7d"
        st.rerun()

    with st.expander(t["ver_porque"]):
        c_g1, c_g2 = st.columns(2)
        c_g1.metric("Δ T° mín (IA - GFS)", f"{comp['delta_tmin']:+.1f} °C")
        c_g2.metric("Δ Viento (IA - GFS)", f"{comp['delta_vmax']:+.1f} m/s")
        df_comp = pd.DataFrame(
            {"GFS 27 km (°C)": comp["t_gfs"], "Modelo IA 3 km (°C)": comp["t_ia"]},
            index=comp["fechas_lima"],
        )
        st.line_chart(df_comp)

    if modo == "Pronóstico actual":
        zona = dec2["zona_recomendada"]
        destino = t[zona] if zona else dec2["decision"]
        mensaje = (
            f"{APP_NAME} | {sector}\n"
            f"Noche: {dec1['ventana_noche']} (hora de Lima)\n"
            f"Qué hacer: {titulo1}\n"
            f"Mínima prevista: {dec1['tmin_noche']:.1f} °C a las {dec1['hora_critica']}\n"
            f"Pastoreo ({dec2['fecha_manana']}): {destino} (≈ {dec2['alt_sugerida']:.0f} m)"
        )
        st.link_button("Compartir por WhatsApp", f"https://wa.me/?text={quote(mensaje)}")

    with st.expander("¿Qué tan confiable es?"):
        st.markdown(
            "**Umbrales del cobertizo.** El aviso por helada usa 0 °C (Senamhi–FAO). "
            "El umbral preventivo es una adaptación. El enfriamiento por temperatura y viento "
            "se compara con los percentiles locales p90 y p97, calculados en seco con "
            "111 noches de los datos oficiales de entrenamiento (febrero a junio de 2024)."
        )
        st.markdown(
            "**Lluvia.** La lluvia acumulada de las últimas 24 horas se informa aparte "
            "como un factor que puede agravar el frío."
        )
        st.markdown(
            "**Error en temperatura.** Pendiente de incorporar la métrica de validación "
            "del modelo final."
        )

    # Mapa espacial directamente en la primera pantalla
    mostrar_mapa(res_heladas, recursos, t["mapa_titulo"])

    # Botones de navegación inferior
    if st.button(t["btn_comprobar"], type="secondary", use_container_width=True):
        st.session_state["vista"] = "comprobar"
        st.rerun()

# ==================== VISTA 2: PRÓXIMOS 7 DÍAS Y MAPA ====================
elif st.session_state["vista"] == "pronostico_7d":
    if st.button(t["btn_volver"], type="secondary"):
        st.session_state["vista"] = "decisiones"
        st.rerun()

    st.subheader(t["titulo_7d"])
    subvista = st.radio("Vista", ["Pronóstico", "Mapa"], horizontal=True, label_visibility="collapsed")

    if subvista == "Pronóstico":
        st.caption("La helada de cada noche se evalúa de 18:00 a 07:00 del día siguiente (hora de Lima).")
        fechas_dt = pd.DatetimeIndex(comp["fechas_lima"])
        temperaturas = pd.Series(comp["t_ia"], index=fechas_dt.date)
        extremos = temperaturas.groupby(level=0).agg(["min", "max"])
        filas_semana = []
        for dia in res["semana"]:
            fecha = dia["fecha"]
            pastoreo = dia["pastoreo"]
            helada = dia["helada_noche"]
            etiqueta = " · Orientativo" if dia["orientativo"] else ""
            if pastoreo is None:
                destino = "Sin datos suficientes"
            elif pastoreo["zona_recomendada"] is None:
                destino = "Sector base"
            else:
                destino = t[pastoreo["zona_recomendada"]]
            helada_txt = "Sin datos suficientes" if helada is None else ("Sí" if helada else "No")
            temperatura = ""
            if fecha in extremos.index:
                fila = extremos.loc[fecha]
                temperatura = f'Mín: {fila["min"]:.1f} °C · Máx: {fila["max"]:.1f} °C'
            filas_semana.append(
                f"""<div class="gp-day-row">
    <div>
        <b>{fecha.strftime('%d/%m')}{etiqueta}</b><br>
        Pastoreo: <b>{destino}</b><br>
        ¿Helada esa noche? <b>{helada_txt}</b><br>
        {temperatura}
    </div>
</div>"""
            )
        st.markdown(f'<div class="gp-week">{"".join(filas_semana)}</div>', unsafe_allow_html=True)
    else:
        mostrar_mapa(res_heladas, recursos, t["mapa_titulo"])

# ==================== VISTA 3: COMPROBAR PRONÓSTICO ====================
elif st.session_state["vista"] == "comprobar":
    if st.button(t["btn_volver"], type="secondary"):
        st.session_state["vista"] = "decisiones"
        st.rerun()

    st.subheader(t["titulo_comprobar"])
    st.markdown(
        f"""
        <div class="gp-card">
            <div class="gp-card-title">{sector}</div>
            <div class="gp-decision">{t["pregunta_comprobar"]}</div>
            <div class="gp-meta">Pronóstico: <b>{dec1["tmin_noche"]:.1f} °C</b> ({dec1["ventana_noche"]})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    opcion = st.radio(
        "Respuesta",
        options=[t["opt_si"], t["opt_no"], t["opt_nose"]],
        label_visibility="collapsed",
    )
    if st.button(t["btn_guardar"], type="primary", use_container_width=True):
        guardar_observacion(sector, dec1["ventana_noche"], dec1["tmin_noche"], opcion)
        st.success(t["guardado_ok"])