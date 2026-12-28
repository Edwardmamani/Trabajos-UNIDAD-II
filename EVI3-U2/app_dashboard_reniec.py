"""
EVI3-U2 · Dashboard interactivo y presentación narrativa de datos
Demanda de transacciones del RENIEC (2023–2026)

Universidad Nacional del Altiplano – Puno (UNA-Puno)
Escuela Profesional de Ingeniería de Sistemas · Análisis de Datos (SIS323) · 2026-II
Docente: Fredy Collanqui Martinez
Equipo 3:
  - Mamani Zapana Edward (229678)
  - Mamani Panca Roger Golber (228917)
  - Gutierrez Arratia Kevin Diego (227983)

Ejecución:
  .venv/bin/python app_dashboard_reniec.py
  Abrir http://127.0.0.1:8050
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, Input, Output, callback, dcc, html

# ---------------------------------------------------------------------------
# 1. Carga única de datos y resultados precomputados (fuera de callbacks)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datos_procesados"

df = pd.read_csv(DATA_DIR / "reniec_normalizado.csv", parse_dates=["FECHA"], low_memory=False)
metricas = json.loads((DATA_DIR / "metricas_modelos.json").read_text(encoding="utf-8"))
ts_data = json.loads((DATA_DIR / "serie_tiempo_resultados.json").read_text(encoding="utf-8"))

CALIDAD = metricas["calidad_datos"]
REG = metricas["regresion"]
CLF = metricas["clasificacion"]

# Paleta sobria y con intención (alineada a G-14)
NAVY = "#1b365d"
ORANGE = "#eb6834"  # hallazgo clave / alerta
TEAL = "#0f766e"    # foco regional (Puno) / modelo elegido
SLATE = "#64748b"
GRAY = "#cbd5e1"
BG_PAGE = "#f4f6f9"
CARD_BG = "#ffffff"
TEXT_DARK = "#1e293b"
BORDER = "#e2e8f0"

BASE_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=TEXT_DARK, size=12),
    paper_bgcolor=CARD_BG,
    plot_bgcolor=CARD_BG,
    margin=dict(l=48, r=24, t=58, b=46),
    hoverlabel=dict(bgcolor="#ffffff", font_size=12),
)


def fmt_int(n: float | int) -> str:
    return f"{int(round(n)):,}".replace(",", " ")


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f} %"


def filtrar_df(anio: str, ambito: str, depto: str, tipo: str) -> pd.DataFrame:
    d = df
    if anio and anio != "TODOS":
        d = d[d["ANIO"] == int(anio)]
    if ambito and ambito != "TODOS":
        d = d[d["AMBITO"] == ambito]
    if depto and depto != "TODOS":
        d = d[d["DEPARTAMENTO"] == depto]
    if tipo and tipo != "TODOS":
        d = d[d["TIPO_TRANSACCION"] == tipo]
    return d


# ---------------------------------------------------------------------------
# 2. Componentes de interfaz
# ---------------------------------------------------------------------------
CARD_STYLE = {
    "backgroundColor": CARD_BG,
    "border": f"1px solid {BORDER}",
    "borderRadius": "10px",
    "padding": "14px 16px",
    "boxShadow": "0 1px 3px rgba(15, 23, 42, 0.05)",
}


def kpi_card(titulo: str, valor_id: str, subtitulo_id: str, color_borde: str = NAVY) -> html.Div:
    return html.Div(
        [
            html.Div(titulo, style={"fontSize": "11px", "fontWeight": "600", "color": SLATE, "textTransform": "uppercase", "letterSpacing": "0.04em"}),
            html.Div(id=valor_id, style={"fontSize": "22px", "fontWeight": "700", "color": TEXT_DARK, "marginTop": "4px"}),
            html.Div(id=subtitulo_id, style={"fontSize": "11.5px", "color": SLATE, "marginTop": "2px"}),
        ],
        style={**CARD_STYLE, "borderTop": f"4px solid {color_borde}", "flex": "1", "minWidth": "175px"},
    )


def static_kpi_card(titulo: str, valor: str, subtitulo: str, color_borde: str = TEAL) -> html.Div:
    return html.Div(
        [
            html.Div(titulo, style={"fontSize": "11px", "fontWeight": "600", "color": SLATE, "textTransform": "uppercase", "letterSpacing": "0.04em"}),
            html.Div(valor, style={"fontSize": "22px", "fontWeight": "700", "color": TEXT_DARK, "marginTop": "4px"}),
            html.Div(subtitulo, style={"fontSize": "11.5px", "color": SLATE, "marginTop": "2px"}),
        ],
        style={**CARD_STYLE, "borderTop": f"4px solid {color_borde}", "flex": "1", "minWidth": "175px"},
    )


ANIOS_OPTS = [{"label": "Todos (2023–2026)", "value": "TODOS"}] + [
    {"label": str(y), "value": str(y)} for y in sorted(df["ANIO"].unique())
]
AMBITO_OPTS = [
    {"label": "Todos (Nacional + Exterior)", "value": "TODOS"},
    {"label": "Solo Nacional (25 regiones)", "value": "NACIONAL"},
    {"label": "Solo Exterior (Consulados)", "value": "EXTERIOR"},
]
TIPO_OPTS = [{"label": "Todos los trámites", "value": "TODOS"}] + [
    {"label": t, "value": t} for t in sorted(df["TIPO_TRANSACCION"].unique())
]

REG_MULT = REG["modelos"][1]
CLF_LOGREG = CLF["modelos"][0]

# ---------------------------------------------------------------------------
# 3. Figuras estáticas / base para Pestaña 3 (Series de tiempo) y Pestaña 2 (Regresión)
# ---------------------------------------------------------------------------
def build_fig_reg_comparacion() -> go.Figure:
    nombres = ["Lineal simple\n(solo rezago t−1)", "Lineal múltiple\n(historial + servicio + región + mes)"]
    r2_cv = [m["cv_r2_mean"] for m in REG["modelos"]]
    r2_test = [m["test_r2"] for m in REG["modelos"]]
    fig = go.Figure()
    fig.add_bar(name="Validación cruzada (5 folds)", x=nombres, y=r2_cv, marker_color=GRAY, text=[f"{v:.3f}" for v in r2_cv], textposition="outside")
    fig.add_bar(name="Conjunto de prueba (25 %)", x=nombres, y=r2_test, marker_color=NAVY, text=[f"{v:.3f}" for v in r2_test], textposition="outside")
    fig.update_layout(
        **BASE_LAYOUT,
        barmode="group",
        title="La regresión lineal múltiple explica mejor el volumen mensual (R² desde 0)",
        yaxis=dict(title="R²", range=[0, 1.08]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
    )
    return fig


def build_fig_reg_scatter() -> go.Figure:
    mu = REG["muestra_test"]
    y_r = mu["y_real"]
    y_p = mu["y_pred_mult"]
    max_val = max(max(y_r), max(y_p))
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=y_r,
            y=y_p,
            mode="markers",
            marker=dict(color=NAVY, opacity=0.45, size=5),
            name="Observaciones (muestra prueba)",
            hovertemplate="Real: %{x:,.0f} tx<br>Predicho: %{y:,.0f} tx<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            line=dict(color=ORANGE, dash="dash", width=2),
            name="Predicción perfecta (y = x)",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=f"Reales vs. predichos · R² prueba = {REG_MULT['test_r2']:.3f} | RMSE = {fmt_int(REG_MULT['test_rmse'])} tx",
        xaxis_title="Transacciones reales",
        yaxis_title="Transacciones predichas",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
    )
    return fig


def build_fig_reg_residuos() -> go.Figure:
    res = REG["muestra_test"]["residuo_mult"]
    fig = go.Figure(
        go.Histogram(
            x=res,
            nbinsx=50,
            marker_color=TEAL,
            opacity=0.82,
            name="Residuo (real − predicho)",
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color=ORANGE, line_width=2)
    fig.update_layout(
        **BASE_LAYOUT,
        title=f"Residuos centrados cerca de cero (mediana = {REG['residuo_mediana']:+.1f} tx)",
        xaxis_title="Error (transacciones reales − predichas)",
        yaxis_title="Frecuencia (registros)",
        height=300,
    )
    return fig


def build_fig_ts_pronostico() -> go.Figure:
    etq = ts_data["etiquetas"]
    obs = ts_data["valores_observados"]
    reg = ts_data["valores_regularizados"]
    es_obs = ts_data["es_observado"]
    val = ts_data["validacion_ultimos_3m"]
    pro = ts_data["pronostico_6m"]

    fig = go.Figure()
    # Línea regularizada (solo para mostrar continuidad usada en el modelo)
    fig.add_trace(
        go.Scatter(
            x=etq,
            y=reg,
            mode="lines",
            line=dict(color=GRAY, dash="dot", width=2),
            name="Puente interpolado (meses faltantes)",
            hoverinfo="skip",
        )
    )
    # Puntos y tramos observados
    obs_x = [e for e, o in zip(etq, es_obs) if o]
    obs_y = [v for v, o in zip(obs, es_obs) if o]
    fig.add_trace(
        go.Scatter(
            x=obs_x,
            y=obs_y,
            mode="lines+markers",
            line=dict(color=NAVY, width=2.5),
            marker=dict(size=6, color=NAVY),
            name="Transacciones observadas",
            hovertemplate="%{x}: %{y:,.0f} tx<extra></extra>",
        )
    )
    # Validación últimos 3 meses observados
    fig.add_trace(
        go.Scatter(
            x=val["fechas"],
            y=val["pronostico"],
            mode="lines+markers",
            line=dict(color=TEAL, width=2.5, dash="dash"),
            marker=dict(size=7, symbol="diamond", color=TEAL),
            name=f"Validación Holt-Winters (MAPE {val['mape_pct']:.1f} %)",
            hovertemplate="Val. %{x}: %{y:,.0f} tx<extra></extra>",
        )
    )
    # Pronóstico 6 meses futuros
    fig.add_trace(
        go.Scatter(
            x=pro["fechas"],
            y=pro["valores"],
            mode="lines+markers",
            line=dict(color=ORANGE, width=3),
            marker=dict(size=7, color=ORANGE),
            name="Pronóstico 6 meses (referencial)",
            hovertemplate="Pron. %{x}: %{y:,.0f} tx<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title="Serie mensual RENIEC: brechas históricas marcadas y pronóstico referencial a 6 meses",
        xaxis_title="Mes",
        yaxis=dict(title="Transacciones mensuales", rangemode="tozero"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=390,
    )
    return fig


def build_fig_ts_descomp() -> go.Figure:
    etq = ts_data["etiquetas"]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("Tendencia estimada (descomposición aditiva)", "Componente estacional mensual"),
    )
    fig.add_trace(
        go.Scatter(x=etq, y=ts_data["tendencia"], mode="lines", line=dict(color=NAVY, width=2.5), name="Tendencia"),
        row=1,
        col=1,
    )
    est_colors = [ORANGE if v < 0 else TEAL for v in ts_data["estacionalidad"]]
    fig.add_trace(
        go.Bar(x=etq, y=ts_data["estacionalidad"], marker_color=est_colors, name="Estacionalidad"),
        row=2,
        col=1,
    )
    fig.update_layout(
        **BASE_LAYOUT,
        showlegend=False,
        title="Descomposición aditiva (statsmodels, periodo = 12 meses)",
        height=400,
    )
    fig.update_yaxes(title_text="Transacciones", row=1, col=1)
    fig.update_yaxes(title_text="Efecto estacional", row=2, col=1)
    return fig


def build_fig_ts_acf() -> go.Figure:
    lags = ts_data["acf"]["lags"]
    vals = ts_data["acf"]["valores"]
    band = ts_data["acf"]["banda_confianza_95"]
    colors = [ORANGE if abs(v) > band and l > 0 else NAVY if l == 0 else GRAY for l, v in zip(lags, vals)]
    fig = go.Figure()
    fig.add_bar(x=lags, y=vals, marker_color=colors, name="ACF")
    fig.add_hline(y=band, line_dash="dash", line_color=TEAL, annotation_text="+95 %", annotation_position="top right")
    fig.add_hline(y=-band, line_dash="dash", line_color=TEAL, annotation_text="−95 %", annotation_position="bottom right")
    fig.update_layout(
        **BASE_LAYOUT,
        title="Autocorrelación (ACF): lags que superan la banda indican persistencia",
        xaxis_title="Rezago (meses)",
        yaxis=dict(title="Correlación", range=[-1.0, 1.1]),
        height=320,
    )
    return fig


def build_fig_estacional_mes() -> go.Figure:
    rows = ts_data["estacionalidad_mensual"]
    meses = [r["mes"][:3] for r in rows]
    efectos = [r["efecto"] for r in rows]
    colors = [TEAL if v >= 0 else ORANGE for v in efectos]
    fig = go.Figure(
        go.Bar(
            x=meses,
            y=efectos,
            marker_color=colors,
            text=[f"{v/1000:+.0f}k" for v in efectos],
            textposition="outside",
        )
    )
    fig.add_hline(y=0, line_color=SLATE, line_width=1)
    fig.update_layout(
        **BASE_LAYOUT,
        title="Efecto estacional promedio por mes calendario (respecto al nivel medio)",
        xaxis_title="Mes",
        yaxis_title="Transacciones vs. promedio",
        height=320,
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Aplicación Dash y Layout
# ---------------------------------------------------------------------------
app = Dash(__name__, title="EVI3-U2 · Dashboard RENIEC 2023–2026")
server = app.server

TAB_STYLE = {
    "padding": "10px 18px",
    "fontWeight": "600",
    "fontSize": "13.5px",
    "color": SLATE,
    "border": "none",
    "borderBottom": f"2px solid {BORDER}",
    "backgroundColor": "transparent",
}
TAB_SELECTED_STYLE = {
    **TAB_STYLE,
    "color": NAVY,
    "borderBottom": f"3px solid {ORANGE}",
    "backgroundColor": CARD_BG,
}

app.layout = html.Div(
    style={"backgroundColor": BG_PAGE, "minHeight": "100vh", "fontFamily": "Inter, Segoe UI, Arial, sans-serif", "color": TEXT_DARK, "padding": "18px 24px 36px 24px"},
    children=[
        # Encabezado institucional
        html.Div(
            style={
                "backgroundColor": NAVY,
                "color": "#ffffff",
                "borderRadius": "12px",
                "padding": "18px 24px",
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "flexWrap": "wrap",
                "gap": "12px",
                "marginBottom": "16px",
            },
            children=[
                html.Div(
                    [
                        html.Div("UNA-Puno · SIS323 Análisis de Datos · EVI3-U2 (Equipo 3)", style={"fontSize": "11.5px", "opacity": "0.85", "letterSpacing": "0.04em", "textTransform": "uppercase"}),
                        html.H1("Demanda y predicción de transacciones del RENIEC (2023–2026)", style={"fontSize": "22px", "margin": "4px 0 2px 0", "fontWeight": "700"}),
                        html.Div(id="subtitulo-alcance", style={"fontSize": "12.5px", "opacity": "0.9"}),
                    ]
                ),
                html.Div(
                    [
                        html.Div("88,584 registros · 51.2 M transacciones", style={"fontSize": "12px", "fontWeight": "600", "backgroundColor": "rgba(255,255,255,0.14)", "padding": "6px 12px", "borderRadius": "20px"}),
                    ]
                ),
            ],
        ),
        # Barra de filtros interactivos
        html.Div(
            style={**CARD_STYLE, "display": "flex", "flexWrap": "wrap", "gap": "14px", "alignItems": "end", "marginBottom": "16px"},
            children=[
                html.Div(
                    [html.Label("Año", style={"fontSize": "12px", "fontWeight": "600", "color": SLATE, "marginBottom": "4px", "display": "block"}),
                     dcc.Dropdown(id="filtro-anio", options=ANIOS_OPTS, value="TODOS", clearable=False)],
                    style={"flex": "1", "minWidth": "155px"},
                ),
                html.Div(
                    [html.Label("Ámbito", style={"fontSize": "12px", "fontWeight": "600", "color": SLATE, "marginBottom": "4px", "display": "block"}),
                     dcc.Dropdown(id="filtro-ambito", options=AMBITO_OPTS, value="TODOS", clearable=False)],
                    style={"flex": "1.2", "minWidth": "200px"},
                ),
                html.Div(
                    [html.Label("Departamento / Región", style={"fontSize": "12px", "fontWeight": "600", "color": SLATE, "marginBottom": "4px", "display": "block"}),
                     dcc.Dropdown(id="filtro-depto", options=[{"label": "Todos", "value": "TODOS"}], value="TODOS", clearable=False)],
                    style={"flex": "1.4", "minWidth": "220px"},
                ),
                html.Div(
                    [html.Label("Tipo de transacción", style={"fontSize": "12px", "fontWeight": "600", "color": SLATE, "marginBottom": "4px", "display": "block"}),
                     dcc.Dropdown(id="filtro-tipo", options=TIPO_OPTS, value="TODOS", clearable=False)],
                    style={"flex": "1.5", "minWidth": "230px"},
                ),
            ],
        ),
        # KPIs superiores
        html.Div(
            style={"display": "flex", "flexWrap": "wrap", "gap": "12px", "marginBottom": "16px"},
            children=[
                kpi_card("Transacciones (filtro)", "kpi-tx", "kpi-tx-sub", NAVY),
                kpi_card("Oficinas / locales activos", "kpi-locales", "kpi-locales-sub", NAVY),
                kpi_card("Trámite principal", "kpi-lider", "kpi-lider-sub", ORANGE),
                static_kpi_card(
                    "Regresión múltiple (D)",
                    f"R² = {REG_MULT['test_r2']:.3f}",
                    f"RMSE prueba: {fmt_int(REG_MULT['test_rmse'])} tx",
                    TEAL,
                ),
                static_kpi_card(
                    "Clasificador alta demanda (E)",
                    f"F1 = {CLF_LOGREG['test_f1']:.3f}",
                    f"Recall: {CLF_LOGREG['test_recall']:.3f} (umbral ≥ {fmt_int(CLF['umbral_alta_demanda_tx'])} tx)",
                    TEAL,
                ),
            ],
        ),
        # Pestañas principales
        dcc.Tabs(
            id="tabs-principales",
            value="tab-panorama",
            children=[
                # ── TAB 1: PANORAMA Y HALLAZGOS (F) ──
                dcc.Tab(
                    label="1. Panorama y Hallazgos (F)",
                    value="tab-panorama",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED_STYLE,
                    children=[
                        html.Div(
                            style={"marginTop": "14px", "display": "flex", "flexDirection": "column", "gap": "14px"},
                            children=[
                                html.Div(dcc.Graph(id="fig-evolucion"), style=CARD_STYLE),
                                html.Div(
                                    style={"display": "flex", "flexWrap": "wrap", "gap": "14px"},
                                    children=[
                                        html.Div(dcc.Graph(id="fig-departamentos"), style={**CARD_STYLE, "flex": "1.2", "minWidth": "380px"}),
                                        html.Div(dcc.Graph(id="fig-tipos"), style={**CARD_STYLE, "flex": "1", "minWidth": "340px"}),
                                    ],
                                ),
                            ],
                        )
                    ],
                ),
                # ── TAB 2: MODELADO PREDICTIVO (D y E) ──
                dcc.Tab(
                    label="2. Modelado Predictivo (D y E)",
                    value="tab-modelos",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED_STYLE,
                    children=[
                        html.Div(
                            style={"marginTop": "14px", "display": "flex", "flexDirection": "column", "gap": "14px"},
                            children=[
                                html.Div(
                                    [
                                        html.H3("Criterio D · Regresión para estimar el volumen mensual por oficina y trámite", style={"margin": "0 0 8px 0", "fontSize": "16px", "color": NAVY}),
                                        html.P(
                                            f"Se evaluaron {fmt_int(REG['n_registros_con_historial'])} registros con historial previo (sin fuga de datos). "
                                            f"El modelo múltiple reduce el error frente al modelo simple y explica el {REG_MULT['test_r2']*100:.1f} % de la varianza en prueba.",
                                            style={"margin": "0 0 10px 0", "fontSize": "13px", "color": SLATE},
                                        ),
                                        html.Div(
                                            style={"display": "flex", "flexWrap": "wrap", "gap": "14px"},
                                            children=[
                                                html.Div(dcc.Graph(figure=build_fig_reg_comparacion()), style={"flex": "1", "minWidth": "340px"}),
                                                html.Div(dcc.Graph(figure=build_fig_reg_scatter()), style={"flex": "1.1", "minWidth": "360px"}),
                                            ],
                                        ),
                                        dcc.Graph(figure=build_fig_reg_residuos()),
                                    ],
                                    style=CARD_STYLE,
                                ),
                                html.Div(
                                    [
                                        html.H3("Criterio E · Clasificación de oficinas de alta demanda (percentil 75)", style={"margin": "0 0 6px 0", "fontSize": "16px", "color": NAVY}),
                                        html.P(
                                            f"Definimos ALTA DEMANDA cuando un registro alcanza ≥ {fmt_int(CLF['umbral_alta_demanda_tx'])} transacciones/mes "
                                            "(25 % de casos más cargados). Para la gestión operativa de ventanillas priorizamos Recall y F1-score "
                                            "sobre exactitud simple, para no dejar sin personal a una oficina crítica.",
                                            style={"margin": "0 0 12px 0", "fontSize": "13px", "color": SLATE},
                                        ),
                                        html.Table(
                                            style={"width": "100%", "borderCollapse": "collapse", "fontSize": "13px", "marginBottom": "16px"},
                                            children=[
                                                html.Thead(
                                                    html.Tr(
                                                        [
                                                            html.Th(h, style={"textAlign": "left" if i == 0 else "right", "padding": "8px 10px", "borderBottom": f"2px solid {NAVY}", "color": NAVY})
                                                            for i, h in enumerate(["Modelo", "Exactitud", "Precision", "Recall", "F1-score", "CV Recall (5-fold)"])
                                                        ]
                                                    )
                                                ),
                                                html.Tbody(
                                                    [
                                                        html.Tr(
                                                            [
                                                                html.Td(m["nombre"], style={"padding": "8px 10px", "fontWeight": "600" if i == 0 else "400", "borderBottom": f"1px solid {BORDER}"}),
                                                                html.Td(f"{m['test_accuracy']:.3f}", style={"textAlign": "right", "padding": "8px 10px", "borderBottom": f"1px solid {BORDER}"}),
                                                                html.Td(f"{m['test_precision']:.3f}", style={"textAlign": "right", "padding": "8px 10px", "borderBottom": f"1px solid {BORDER}"}),
                                                                html.Td(f"{m['test_recall']:.3f}", style={"textAlign": "right", "padding": "8px 10px", "fontWeight": "600", "color": TEAL, "borderBottom": f"1px solid {BORDER}"}),
                                                                html.Td(f"{m['test_f1']:.3f}", style={"textAlign": "right", "padding": "8px 10px", "fontWeight": "600", "borderBottom": f"1px solid {BORDER}"}),
                                                                html.Td(f"{m['cv_recall_mean']:.3f} ± {m['cv_recall_std']:.3f}", style={"textAlign": "right", "padding": "8px 10px", "borderBottom": f"1px solid {BORDER}", "color": SLATE}),
                                                            ]
                                                        )
                                                        for i, m in enumerate(CLF["modelos"])
                                                    ]
                                                ),
                                            ],
                                        ),
                                        html.Div(
                                            style={"backgroundColor": "#f8fafc", "border": f"1px solid {BORDER}", "borderRadius": "8px", "padding": "12px 16px", "marginBottom": "12px"},
                                            children=[
                                                html.Label("Ajustar umbral de decisión (Regresión logística):", style={"fontWeight": "600", "fontSize": "13px", "color": NAVY, "display": "block", "marginBottom": "8px"}),
                                                dcc.Slider(
                                                    id="slider-umbral",
                                                    min=0.15,
                                                    max=0.85,
                                                    step=0.05,
                                                    value=0.50,
                                                    marks={round(x, 2): f"{x:.2f}" for x in [0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85]},
                                                ),
                                                html.Div(id="resumen-umbral", style={"marginTop": "8px", "fontSize": "13px", "color": TEXT_DARK, "fontWeight": "500"}),
                                            ],
                                        ),
                                        html.Div(
                                            style={"display": "flex", "flexWrap": "wrap", "gap": "14px"},
                                            children=[
                                                html.Div(dcc.Graph(id="fig-matriz-confusion"), style={"flex": "1", "minWidth": "340px"}),
                                                html.Div(dcc.Graph(id="fig-curva-umbral"), style={"flex": "1.2", "minWidth": "360px"}),
                                            ],
                                        ),
                                    ],
                                    style=CARD_STYLE,
                                ),
                            ],
                        )
                    ],
                ),
                # ── TAB 3: SERIES DE TIEMPO (G) ──
                dcc.Tab(
                    label="3. Series de Tiempo y Pronóstico (G)",
                    value="tab-series",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED_STYLE,
                    children=[
                        html.Div(
                            style={"marginTop": "14px", "display": "flex", "flexDirection": "column", "gap": "14px"},
                            children=[
                                html.Div(
                                    [
                                        html.Div(
                                            f"Herramienta avanzada: {ts_data['metodo']} · "
                                            f"Validación últimos 3 meses observados → MAPE: {ts_data['validacion_ultimos_3m']['mape_pct']:.2f} % | "
                                            f"MAE: {fmt_int(ts_data['validacion_ultimos_3m']['mae'])} tx",
                                            style={"fontSize": "13px", "fontWeight": "600", "color": TEAL, "marginBottom": "6px"},
                                        ),
                                        dcc.Graph(figure=build_fig_ts_pronostico()),
                                        html.Div(
                                            f"Nota metodológica (honestidad de datos): {ts_data['nota_metodologica']}",
                                            style={"backgroundColor": "#fff7ed", "borderLeft": f"4px solid {ORANGE}", "padding": "10px 14px", "fontSize": "12.5px", "color": "#7c2d12", "borderRadius": "4px", "marginTop": "6px"},
                                        ),
                                    ],
                                    style=CARD_STYLE,
                                ),
                                html.Div(dcc.Graph(figure=build_fig_ts_descomp()), style=CARD_STYLE),
                                html.Div(
                                    style={"display": "flex", "flexWrap": "wrap", "gap": "14px"},
                                    children=[
                                        html.Div(dcc.Graph(figure=build_fig_ts_acf()), style={**CARD_STYLE, "flex": "1", "minWidth": "340px"}),
                                        html.Div(dcc.Graph(figure=build_fig_estacional_mes()), style={**CARD_STYLE, "flex": "1", "minWidth": "340px"}),
                                    ],
                                ),
                            ],
                        )
                    ],
                ),
                # ── TAB 4: CALIDAD Y ÉTICA DE DATOS ──
                dcc.Tab(
                    label="4. Calidad y Ética",
                    value="tab-calidad",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED_STYLE,
                    children=[
                        html.Div(
                            style={"marginTop": "14px", "display": "flex", "flexDirection": "column", "gap": "14px"},
                            children=[
                                html.Div(
                                    [
                                        html.H3("Diagnóstico y limpieza reproducible (sin eliminar registros)", style={"margin": "0 0 10px 0", "fontSize": "16px", "color": NAVY}),
                                        html.Div(
                                            style={"display": "flex", "flexWrap": "wrap", "gap": "12px"},
                                            children=[
                                                static_kpi_card("Meses numéricos 2026", fmt_int(CALIDAD["meses_numericos_corregidos"]), "202607.0 → JULIO, etc.", ORANGE),
                                                static_kpi_card("Textos con codificación dañada", fmt_int(CALIDAD["celdas_codificacion_corregidas"]), "¥ / Ã\x91 → Ñ (ej. CAÑETE)", ORANGE),
                                                static_kpi_card("Nulos en DISTRITO (2026)", fmt_int(CALIDAD["nulos_distrito_2026"]), "Imputado como NO REPORTADO", NAVY),
                                                static_kpi_card("Ámbito diferenciado", f"{CALIDAD['departamentos_nacionales']} reg. / {CALIDAD['ciudades_consulados_exterior']} ext.", "Nacional vs Consulados 2025–2026", TEAL),
                                            ],
                                        ),
                                    ],
                                    style=CARD_STYLE,
                                ),
                                html.Div(
                                    [
                                        html.H3("Reflexión ética y uso responsable del modelo", style={"margin": "0 0 8px 0", "fontSize": "16px", "color": NAVY}),
                                        html.Ul(
                                            style={"fontSize": "13.5px", "lineHeight": "1.65", "color": TEXT_DARK, "margin": "0", "paddingLeft": "20px"},
                                            children=[
                                                html.Li([html.B("Alcance de los datos: "), "88,584 registros mensuales del RENIEC (abril 2023 – septiembre 2026), con brechas documentadas en 2024-07..12 y 2025-10..12."]),
                                                html.Li([html.B("Error y riesgo operativo: "), "En clasificación, un falso negativo implica no reforzar una oficina con alta demanda (colas más largas para el ciudadano); por ello se permite bajar el umbral para subir Recall."]),
                                                html.Li([html.B("Sesgo de cobertura: "), "Los consulados en el exterior recién aparecen en 2025–2026 y en 2026 no se reporta distrito; comparar totales anuales sin filtrar ámbito o meses disponibles llevaría a conclusiones erróneas."]),
                                                html.Li([html.B("Decisiones humanas: "), "Los modelos y el pronóstico son apoyo para planificación de ventanillas y campañas de DNI, no reemplazan la evaluación local de cada oficina regional."]),
                                            ],
                                        ),
                                    ],
                                    style=CARD_STYLE,
                                ),
                            ],
                        )
                    ],
                ),
            ],
        ),
        # Pie de página
        html.Div(
            "Equipo 3: Mamani Zapana Edward · Mamani Panca Roger Golber · Gutierrez Arratia Kevin Diego · "
            "Análisis de Datos (SIS323) · UNA-Puno 2026-II · Fuente: RENIEC (dataset del curso)",
            style={"textAlign": "center", "fontSize": "11.5px", "color": SLATE, "marginTop": "22px"},
        ),
    ],
)


# ---------------------------------------------------------------------------
# 5. Callbacks interactivos
# ---------------------------------------------------------------------------
@callback(
    Output("filtro-depto", "options"),
    Output("filtro-depto", "value"),
    Input("filtro-ambito", "value"),
)
def actualizar_opciones_depto(ambito: str):
    if ambito == "NACIONAL":
        lista = sorted(df.loc[df["AMBITO"] == "NACIONAL", "DEPARTAMENTO"].unique())
    elif ambito == "EXTERIOR":
        lista = sorted(df.loc[df["AMBITO"] == "EXTERIOR", "DEPARTAMENTO"].unique())
    else:
        lista = sorted(df["DEPARTAMENTO"].unique())
    opts = [{"label": "Todos", "value": "TODOS"}] + [{"label": x, "value": x} for x in lista]
    return opts, "TODOS"


@callback(
    Output("subtitulo-alcance", "children"),
    Output("kpi-tx", "children"),
    Output("kpi-tx-sub", "children"),
    Output("kpi-locales", "children"),
    Output("kpi-locales-sub", "children"),
    Output("kpi-lider", "children"),
    Output("kpi-lider-sub", "children"),
    Output("fig-evolucion", "figure"),
    Output("fig-departamentos", "figure"),
    Output("fig-tipos", "figure"),
    Input("filtro-anio", "value"),
    Input("filtro-ambito", "value"),
    Input("filtro-depto", "value"),
    Input("filtro-tipo", "value"),
)
def actualizar_panorama(anio: str, ambito: str, depto: str, tipo: str):
    d = filtrar_df(anio, ambito, depto, tipo)
    sub = f"Alcance activo → Año: {anio} · Ámbito: {ambito} · Región: {depto} · Trámite: {tipo}"

    if d.empty:
        fig_vacio = go.Figure().update_layout(**BASE_LAYOUT, title="Sin registros para esta combinación de filtros")
        return sub, "0", "Sin datos", "0", "Sin datos", "—", "0 %", fig_vacio, fig_vacio, fig_vacio

    total_tx = int(d["TRANSACCIONES"].sum())
    pct_nacional = d.loc[d["AMBITO"] == "NACIONAL", "TRANSACCIONES"].sum() / max(total_tx, 1)
    n_locales = int(d["LOCAL"].nunique())
    n_meses = int(d["FECHA"].nunique())

    por_tipo = d.groupby("TIPO_TRANSACCION")["TRANSACCIONES"].sum().sort_values(ascending=False)
    lider_nombre = por_tipo.index[0]
    lider_pct = por_tipo.iloc[0] / max(total_tx, 1)

    # 1. Evolución mensual
    evo = d.groupby("FECHA", as_index=False)["TRANSACCIONES"].sum().sort_values("FECHA")
    fig_evo = go.Figure(
        go.Scatter(
            x=evo["FECHA"],
            y=evo["TRANSACCIONES"],
            mode="lines+markers",
            line=dict(color=NAVY, width=2.6),
            marker=dict(size=6, color=ORANGE),
            hovertemplate="%{x|%b %Y}: %{y:,.0f} tx<extra></extra>",
        )
    )
    fig_evo.update_layout(
        **BASE_LAYOUT,
        title=f"Evolución mensual de transacciones ({n_meses} meses observados en el filtro)",
        xaxis_title="Mes (solo meses reportados)",
        yaxis=dict(title="Transacciones", rangemode="tozero"),
        height=320,
    )

    # 2. Top departamentos / regiones (color intencional: #1 en naranja, PUNO en verde teal)
    dep = (
        d.groupby("DEPARTAMENTO", as_index=False)["TRANSACCIONES"]
        .sum()
        .sort_values("TRANSACCIONES", ascending=False)
        .head(12)
        .sort_values("TRANSACCIONES", ascending=True)
    )
    colores_dep = []
    max_dep = dep["DEPARTAMENTO"].iloc[-1]
    for nom in dep["DEPARTAMENTO"]:
        if nom == "PUNO":
            colores_dep.append(TEAL)
        elif nom == max_dep:
            colores_dep.append(ORANGE)
        else:
            colores_dep.append(GRAY)

    fig_dep = go.Figure(
        go.Bar(
            y=dep["DEPARTAMENTO"],
            x=dep["TRANSACCIONES"],
            orientation="h",
            marker_color=colores_dep,
            text=[f"{v/1_000_000:.2f} M" if v >= 1_000_000 else f"{v/1_000:.1f} k" for v in dep["TRANSACCIONES"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:,.0f} tx<extra></extra>",
        )
    )
    fig_dep.update_layout(
        **BASE_LAYOUT,
        title="Regiones con mayor demanda (líder en naranja; Puno en verde)",
        xaxis=dict(title="Transacciones acumuladas", rangemode="tozero"),
        yaxis_title="",
        height=370,
    )

    # 3. Composición por tipo de transacción
    pt_df = por_tipo.reset_index().sort_values("TRANSACCIONES", ascending=True)
    colores_t = [ORANGE if t == lider_nombre else NAVY if i >= len(pt_df) - 2 else GRAY for i, t in enumerate(pt_df["TIPO_TRANSACCION"])]
    fig_tipo = go.Figure(
        go.Bar(
            y=pt_df["TIPO_TRANSACCION"],
            x=pt_df["TRANSACCIONES"],
            orientation="h",
            marker_color=colores_t,
            text=[f"{(v/total_tx)*100:.1f} %" for v in pt_df["TRANSACCIONES"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:,.0f} tx<extra></extra>",
        )
    )
    fig_tipo.update_layout(
        **BASE_LAYOUT,
        title=f"{lider_nombre} concentra el {lider_pct*100:.1f} % del volumen",
        xaxis=dict(title="Transacciones", rangemode="tozero"),
        yaxis_title="",
        height=370,
    )

    return (
        sub,
        fmt_int(total_tx),
        f"{fmt_pct(pct_nacional)} ámbito nacional",
        fmt_int(n_locales),
        f"{n_meses} meses observados",
        lider_nombre,
        f"{fmt_pct(lider_pct)} del total filtrado",
        fig_evo,
        fig_dep,
        fig_tipo,
    )


@callback(
    Output("resumen-umbral", "children"),
    Output("fig-matriz-confusion", "figure"),
    Output("fig-curva-umbral", "figure"),
    Input("slider-umbral", "value"),
)
def actualizar_umbral_clf(umbral: float):
    barrido = CLF["barrido_umbral_logreg"]
    fila = min(barrido, key=lambda r: abs(r["umbral"] - float(umbral)))

    texto = (
        f"Umbral = {fila['umbral']:.2f} → "
        f"Precision: {fila['precision']:.3f} | Recall: {fila['recall']:.3f} | F1: {fila['f1']:.3f} | "
        f"Oficinas críticas NO detectadas (FN): {fmt_int(fila['fn'])} | Falsas alarmas (FP): {fmt_int(fila['fp'])}"
    )

    z = [[fila["tn"], fila["fp"]], [fila["fn"], fila["tp"]]]
    z_text = [
        [f"VN: {fmt_int(fila['tn'])}", f"FP: {fmt_int(fila['fp'])}"],
        [f"FN: {fmt_int(fila['fn'])}", f"VP: {fmt_int(fila['tp'])}"],
    ]
    fig_cm = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred: Regular", "Pred: Alta demanda"],
            y=["Real: Regular", "Real: Alta demanda"],
            text=z_text,
            texttemplate="%{text}",
            textfont={"size": 14, "color": "#0f172a"},
            colorscale=[[0, "#e2e8f0"], [1, "#0f766e"]],
            showscale=False,
        )
    )
    fig_cm.update_layout(
        **BASE_LAYOUT,
        title=f"Matriz de confusión (Regresión logística, umbral {fila['umbral']:.2f})",
        yaxis_autorange="reversed",
        height=310,
    )

    umb_x = [r["umbral"] for r in barrido]
    fig_curva = go.Figure()
    fig_curva.add_trace(go.Scatter(x=umb_x, y=[r["precision"] for r in barrido], mode="lines+markers", name="Precision", line=dict(color=NAVY, width=2.2)))
    fig_curva.add_trace(go.Scatter(x=umb_x, y=[r["recall"] for r in barrido], mode="lines+markers", name="Recall (prioritario)", line=dict(color=TEAL, width=2.5)))
    fig_curva.add_trace(go.Scatter(x=umb_x, y=[r["f1"] for r in barrido], mode="lines+markers", name="F1-score", line=dict(color=ORANGE, width=2.2, dash="dash")))
    fig_curva.add_vline(x=fila["umbral"], line_dash="dot", line_color=TEXT_DARK, line_width=1.8)
    fig_curva.update_layout(
        **BASE_LAYOUT,
        title="Equilibrio Precision / Recall / F1 según el umbral de decisión",
        xaxis_title="Umbral de probabilidad",
        yaxis=dict(title="Métrica", range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=310,
    )
    return texto, fig_cm, fig_curva


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
