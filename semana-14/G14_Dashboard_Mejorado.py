"""
Guía de Práctica N° 14 · Narración de datos y presentación efectiva
Dashboard interactivo mejorado — Mesa de Ayuda de TI (Municipalidad, 2025)

Universidad Nacional del Altiplano – Puno (UNA-Puno)
Escuela Profesional de Ingeniería de Sistemas · Análisis de Datos (SIS323) · 2026-II
Docente: Fredy Collanqui Martinez
Integrantes (Equipo 3):
  - Mamani Zapana Edward (229678)
  - Mamani Panca Roger Golber (228917)
  - Gutierrez Arratia Kevin Diego (227983)

Mejoras implementadas respecto a la G-13 (Plantillas B y C · Tabla 20):
  1. Filtro de oficina con etiqueta visible y subtítulo dinámico de alcance/período.
  2. Títulos explicativos que enuncian la conclusión (en lugar de títulos descriptivos).
  3. Color con intención: naranja (#eb6834) solo para el hallazgo clave; gris (#c2c2c2) para contexto.
  4. Honestidad visual (Tabla 20): todas las barras parten en cero, período completo 2025,
     etiquetas directas y eliminación de gráficos saturados o que no sostienen el mensaje.
  5. Nota explicativa clara en el diagrama de caja (mediana vs. casos atípicos).
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import os
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, callback, dcc, html

# ---------------------------------------------------------------------------
# 1. Carga única de datos (fuera del callback, según regla de oro de G-13)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RUTAS_CANDIDATAS = [
    BASE_DIR / "mesa_ayuda_limpia.csv",
    BASE_DIR / "mesaayudalimpiacsv.csv",
    BASE_DIR.parent / "semana-13" / "mesaayudalimpiacsv.csv",
    Path("mesa_ayuda_limpia.csv"),
    Path("mesaayudalimpiacsv.csv"),
]

RUTA_DATOS = next((p for p in RUTAS_CANDIDATAS if p.exists()), None)
if RUTA_DATOS is None:
    raise FileNotFoundError(
        "No se encontró 'mesa_ayuda_limpia.csv'. Colóquelo en la misma carpeta del script."
    )

mesa = pd.read_csv(RUTA_DATOS, parse_dates=["fecha_registro"])

DIAS_ORDEN = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes"]
PRIORIDADES_ORDEN = ["Alta", "Media", "Baja"]
OFICINAS = sorted(mesa["oficina"].unique())
OFICINA_INICIAL = os.environ.get("G14_OFICINA_INICIAL", "Todas")
if OFICINA_INICIAL != "Todas" and OFICINA_INICIAL not in OFICINAS:
    OFICINA_INICIAL = "Todas"

# Paleta sobria e intencional (Semana 14: gris para contexto, color fuerte para el mensaje)
COLOR_DESTACADO = "#eb6834"
COLOR_CONTEXTO = "#c2c2c2"
COLOR_TEXTO = "#1e293b"
COLOR_SUBTEXTO = "#475569"
COLOR_BORDE = "#e2e8f0"
COLOR_FONDO = "#f8fafc"
COLOR_CAJA = "#64748b"


def fmt_dec(valor: float, decimales: int = 1) -> str:
    """Formatea un número con redondeo estándar (mitad hacia arriba) y coma decimal."""
    q = Decimal("1") if decimales == 0 else Decimal("1." + "0" * decimales)
    redondeado = Decimal(str(round(float(valor), decimales + 4))).quantize(
        q, rounding=ROUND_HALF_UP
    )
    return str(redondeado).replace(".", ",")


def tarjeta_kpi(titulo: str, id_valor: str, id_detalle: str, acento: bool = False):
    """Construye una tarjeta KPI compacta y uniforme."""
    borde_izq = f"4px solid {COLOR_DESTACADO}" if acento else f"4px solid #94a3b8"
    color_num = COLOR_DESTACADO if acento else COLOR_TEXTO
    return html.Div(
        [
            html.Div(
                titulo,
                style={
                    "fontSize": "12.5px",
                    "fontWeight": "600",
                    "color": COLOR_SUBTEXTO,
                    "textTransform": "uppercase",
                    "letterSpacing": "0.03em",
                },
            ),
            html.Div(
                id=id_valor,
                style={
                    "fontSize": "28px",
                    "fontWeight": "700",
                    "color": color_num,
                    "lineHeight": "1.2",
                    "marginTop": "4px",
                },
            ),
            html.Div(
                id=id_detalle,
                style={
                    "fontSize": "12px",
                    "color": COLOR_SUBTEXTO,
                    "marginTop": "3px",
                },
            ),
        ],
        style={
            "flex": "1",
            "minWidth": "190px",
            "padding": "12px 15px",
            "border": f"1px solid {COLOR_BORDE}",
            "borderLeft": borde_izq,
            "borderRadius": "8px",
            "backgroundColor": "#ffffff",
            "boxShadow": "0 1px 2px rgba(15, 23, 42, 0.04)",
        },
    )


def construir_figuras(oficina: str):
    """Calcula KPIs y figuras explicativas honestas para la oficina seleccionada."""
    datos = mesa if oficina == "Todas" else mesa[mesa["oficina"] == oficina]
    n_total = len(datos)
    mediana_h = float(datos["tiempo_atencion_h"].median())
    satisf_media = float(datos["satisfaccion"].mean())
    n_satisf = int(datos["satisfaccion"].notna().sum())

    # --- Datos por día de la semana ---
    por_dia = (
        datos["dia_semana"]
        .value_counts()
        .reindex(DIAS_ORDEN, fill_value=0)
        .rename_axis("dia")
        .reset_index(name="incidencias")
    )
    lunes_n = int(por_dia.loc[por_dia["dia"] == "Lunes", "incidencias"].iloc[0])
    lunes_pct = (100.0 * lunes_n / n_total) if n_total else 0.0
    dia_pico = por_dia.loc[por_dia["incidencias"].idxmax(), "dia"]
    pico_n = int(por_dia["incidencias"].max())
    prom_otros = float(por_dia.loc[por_dia["dia"] != "Lunes", "incidencias"].mean())

    # Destacamos Lunes (eje del relato) si lidera o empata; si otra oficina tiene otro pico, lo indicamos honestamente
    dia_destacado = "Lunes" if lunes_n == pico_n else dia_pico
    por_dia["grupo_color"] = por_dia["dia"].eq(dia_destacado).map(
        {True: "Destacado", False: "Contexto"}
    )

    if oficina == "Todas":
        titulo_dia = (
            f"Los lunes concentran {lunes_n} incidencias (1 de cada 4), "
            f"+{100 * (lunes_n / prom_otros - 1):.0f} % sobre el resto de días"
        )
    elif dia_destacado == "Lunes":
        titulo_dia = (
            f"En {oficina}, los lunes concentran el pico con {lunes_n} incidencias "
            f"({fmt_dec(lunes_pct)} % del total)"
        )
    else:
        titulo_dia = (
            f"En {oficina}, {dia_destacado.lower()} lidera con {pico_n} incidencias "
            f"(lunes registra {lunes_n})"
        )

    fig_dia = px.bar(
        por_dia,
        x="dia",
        y="incidencias",
        color="grupo_color",
        text="incidencias",
        template="plotly_white",
        color_discrete_map={"Destacado": COLOR_DESTACADO, "Contexto": COLOR_CONTEXTO},
        labels={"dia": "", "incidencias": "Incidencias"},
        title=titulo_dia,
    )
    fig_dia.update_traces(
        textposition="outside",
        textfont={"size": 12, "color": COLOR_TEXTO},
        hovertemplate="<b>%{x}</b><br>Incidencias: %{y}<extra></extra>",
        cliponaxis=False,
    )
    fig_dia.update_yaxes(
        range=[0, max(pico_n * 1.22, 10)],  # Barras siempre desde cero (Tabla 20)
        showgrid=True,
        gridcolor="#f1f5f9",
        zeroline=True,
        zerolinecolor="#cbd5e1",
        title_text="N.° de incidencias",
    )
    fig_dia.update_xaxes(showgrid=False, title_text="")
    fig_dia.update_layout(
        showlegend=False,
        title={"font": {"size": 14, "color": COLOR_TEXTO}, "x": 0.01, "xanchor": "left"},
        margin={"l": 48, "r": 18, "t": 54, "b": 34},
        height=320,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )

    # --- Datos de demora mediana por categoría ---
    por_cat = (
        datos.groupby("categoria", as_index=False)
        .agg(
            incidencias=("ticket_id", "count"),
            mediana_h=("tiempo_atencion_h", "median"),
            satisf=("satisfaccion", "mean"),
        )
        .sort_values("mediana_h", ascending=True)
    )
    cat_top = por_cat.iloc[-1]["categoria"]
    cat_top_med = float(por_cat.iloc[-1]["mediana_h"])
    resto_med = float(datos.loc[datos["categoria"] != cat_top, "tiempo_atencion_h"].median())
    ratio_med = (cat_top_med / resto_med) if resto_med > 0 else 1.0
    casos_24_tot = int((datos["tiempo_atencion_h"] > 24).sum())
    casos_24_top = int(
        ((datos["categoria"] == cat_top) & (datos["tiempo_atencion_h"] > 24)).sum()
    )

    por_cat["grupo_color"] = por_cat["categoria"].eq(cat_top).map(
        {True: "Destacado", False: "Contexto"}
    )
    por_cat["etiqueta"] = por_cat.apply(
        lambda r: f"{fmt_dec(r['mediana_h'])} h  ({int(r['incidencias'])} casos)",
        axis=1,
    )

    if oficina == "Todas":
        titulo_cat = (
            f"Hardware tarda {fmt_dec(cat_top_med)} h medianas ({fmt_dec(ratio_med)}× el resto) "
            f"y concentra {casos_24_top} de {casos_24_tot} casos >24 h"
        )
    else:
        titulo_cat = (
            f"En {oficina}, {cat_top} lidera la demora con {fmt_dec(cat_top_med)} h medianas "
            f"({casos_24_top}/{casos_24_tot} casos >24 h)"
        )

    fig_cat = px.bar(
        por_cat,
        x="mediana_h",
        y="categoria",
        orientation="h",
        color="grupo_color",
        text="etiqueta",
        template="plotly_white",
        color_discrete_map={"Destacado": COLOR_DESTACADO, "Contexto": COLOR_CONTEXTO},
        custom_data=["incidencias", "satisf"],
        labels={"mediana_h": "Tiempo mediano de atención (horas)", "categoria": ""},
        title=titulo_cat,
    )
    fig_cat.update_traces(
        textposition="outside",
        textfont={"size": 11.5, "color": COLOR_TEXTO},
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Mediana de atención: %{x:.1f} h<br>"
            "Incidencias: %{customdata[0]}<br>"
            "Satisfacción media: %{customdata[1]:.2f} / 5<extra></extra>"
        ),
        cliponaxis=False,
    )
    fig_cat.update_xaxes(
        range=[0, max(cat_top_med * 1.48, 12)],  # Barras siempre desde cero (Tabla 20)
        showgrid=True,
        gridcolor="#f1f5f9",
        zeroline=True,
        zerolinecolor="#cbd5e1",
        title_text="Mediana de tiempo de atención (horas)",
    )
    fig_cat.update_yaxes(showgrid=False, title_text="")
    fig_cat.update_layout(
        showlegend=False,
        title={"font": {"size": 14, "color": COLOR_TEXTO}, "x": 0.01, "xanchor": "left"},
        margin={"l": 128, "r": 24, "t": 54, "b": 38},
        height=320,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )

    # --- Gráfico de apoyo (secundario): Tiempo de atención por prioridad ---
    med_pri = datos.groupby("prioridad")["tiempo_atencion_h"].median().reindex(PRIORIDADES_ORDEN)
    alta_med = float(med_pri.get("Alta", 0.0))
    media_med = float(med_pri.get("Media", 0.0))
    baja_med = float(med_pri.get("Baja", 0.0))
    max_h = float(datos["tiempo_atencion_h"].max()) if n_total else 10.0

    titulo_pri = (
        f"La priorización funciona (Alta: {fmt_dec(alta_med)} h vs. Media: {fmt_dec(media_med)} h "
        f"y Baja: {fmt_dec(baja_med)} h), pero persisten casos extremos"
    )

    fig_pri = px.box(
        datos,
        x="prioridad",
        y="tiempo_atencion_h",
        category_orders={"prioridad": PRIORIDADES_ORDEN},
        template="plotly_white",
        color_discrete_sequence=[COLOR_CAJA],
        hover_data={"categoria": True, "dia_semana": True, "tiempo_atencion_h": ":.1f"},
        labels={"prioridad": "Nivel de prioridad", "tiempo_atencion_h": "Horas de atención"},
        title=titulo_pri,
    )
    fig_pri.update_traces(
        fillcolor="#e2e8f0",
        line={"color": "#475569", "width": 1.6},
        marker={"color": COLOR_DESTACADO, "size": 5, "opacity": 0.72},
    )
    fig_pri.update_yaxes(
        range=[0, max(max_h * 1.12, 10)],  # Escala desde cero (Tabla 20)
        showgrid=True,
        gridcolor="#f1f5f9",
        zeroline=True,
        zerolinecolor="#cbd5e1",
        title_text="Horas de atención",
    )
    fig_pri.update_xaxes(showgrid=False, title_text="")
    fig_pri.update_layout(
        showlegend=False,
        title={"font": {"size": 13.5, "color": COLOR_TEXTO}, "x": 0.01, "xanchor": "left"},
        margin={"l": 54, "r": 20, "t": 48, "b": 30},
        height=245,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )

    # --- Textos de KPIs y subtítulo de contexto ---
    alcance_txt = (
        f"Mostrando: Todas las oficinas (8 áreas) · Período completo ene–dic 2025 · {n_total} incidencias"
        if oficina == "Todas"
        else f"Mostrando: Oficina de {oficina} · Período completo ene–dic 2025 · {n_total} incidencias ({fmt_dec(100 * n_total / len(mesa))} % del total municipal)"
    )

    kpi_total_val = f"{n_total}"
    kpi_total_det = (
        "4 técnicos · 8 oficinas (2025)"
        if oficina == "Todas"
        else f"{fmt_dec(100 * n_total / len(mesa))} % del total municipal"
    )

    kpi_lunes_val = f"{lunes_n} ({fmt_dec(lunes_pct)} %)"
    lunes_manana = int(
        ((datos["dia_semana"] == "Lunes") & (datos["hora"] <= 12)).sum()
    )
    kpi_lunes_det = f"{lunes_manana} ingresan por la mañana (8–12 h)"

    kpi_med_val = f"{fmt_dec(mediana_h)} h"
    kpi_med_det = f"Hardware: {fmt_dec(cat_top_med)} h · {casos_24_tot} casos >24 h"

    kpi_sat_val = f"{fmt_dec(satisf_media, 2)} / 5"
    kpi_sat_det = f"Basado en {n_satisf} encuestas (rango oficinas: 4,23–4,49)"

    return (
        alcance_txt,
        kpi_total_val,
        kpi_total_det,
        kpi_lunes_val,
        kpi_lunes_det,
        kpi_med_val,
        kpi_med_det,
        kpi_sat_val,
        kpi_sat_det,
        fig_dia,
        fig_cat,
        fig_pri,
    )


# ---------------------------------------------------------------------------
# 2. Diseño del tablero (app.layout) — Reducido a lo esencial (Paso 3)
# ---------------------------------------------------------------------------
app = Dash(__name__, title="G-14 · Mesa de Ayuda de TI – Municipalidad")

app.layout = html.Div(
    [
        # Contenedor central con ancho cómodo para lectura ejecutiva
        html.Div(
            [
                # Encabezado con mensaje principal (conclusión primero)
                html.Div(
                    [
                        html.Div(
                            "MESA DE AYUDA DE TI · MUNICIPALIDAD · REPORTE ANUAL 2025",
                            style={
                                "fontSize": "11px",
                                "fontWeight": "700",
                                "letterSpacing": "0.08em",
                                "color": COLOR_DESTACADO,
                                "marginBottom": "4px",
                            },
                        ),
                        html.H1(
                            "Los lunes concentran 1 de cada 4 incidencias y Hardware triplica la demora",
                            style={
                                "fontSize": "22px",
                                "fontWeight": "700",
                                "color": COLOR_TEXTO,
                                "margin": "0 0 6px 0",
                            },
                        ),
                        html.P(
                            "Recomendación para gerencia: reforzar el turno de lunes por la mañana y habilitar stock rápido de repuestos de hardware, midiendo resultados durante tres meses.",
                            style={
                                "fontSize": "13.5px",
                                "color": COLOR_SUBTEXTO,
                                "margin": "0",
                            },
                        ),
                    ],
                    style={
                        "backgroundColor": "#ffffff",
                        "border": f"1px solid {COLOR_BORDE}",
                        "borderRadius": "10px",
                        "padding": "16px 20px",
                        "marginBottom": "12px",
                    },
                ),
                # Barra de filtro claramente etiquetada + contexto activo (mejora de prueba G-13)
                html.Div(
                    [
                        html.Div(
                            [
                                html.Label(
                                    "Selecciona una oficina (actualiza indicadores y gráficos):",
                                    htmlFor="filtro-oficina",
                                    style={
                                        "fontSize": "12.5px",
                                        "fontWeight": "600",
                                        "color": COLOR_TEXTO,
                                        "display": "block",
                                        "marginBottom": "4px",
                                    },
                                ),
                                dcc.Dropdown(
                                    id="filtro-oficina",
                                    options=[
                                        {"label": "Todas las oficinas (vista municipal)", "value": "Todas"}
                                    ]
                                    + [{"label": o, "value": o} for o in OFICINAS],
                                    value=OFICINA_INICIAL,
                                    clearable=False,
                                    style={"width": "320px", "fontSize": "13px"},
                                ),
                            ]
                        ),
                        html.Div(
                            id="texto-alcance",
                            style={
                                "fontSize": "12.5px",
                                "color": COLOR_SUBTEXTO,
                                "backgroundColor": "#f1f5f9",
                                "padding": "8px 12px",
                                "borderRadius": "6px",
                                "alignSelf": "flex-end",
                            },
                        ),
                    ],
                    style={
                        "display": "flex",
                        "flexWrap": "wrap",
                        "justifyContent": "space-between",
                        "alignItems": "center",
                        "gap": "12px",
                        "backgroundColor": "#ffffff",
                        "border": f"1px solid {COLOR_BORDE}",
                        "borderRadius": "10px",
                        "padding": "12px 18px",
                        "marginBottom": "12px",
                    },
                ),
                # Fila de indicadores clave (KPI)
                html.Div(
                    [
                        tarjeta_kpi("Incidencias totales", "kpi-total", "kpi-total-det"),
                        tarjeta_kpi(
                            "Carga de los lunes", "kpi-lunes", "kpi-lunes-det", acento=True
                        ),
                        tarjeta_kpi(
                            "Tiempo mediano", "kpi-mediana", "kpi-mediana-det", acento=True
                        ),
                        tarjeta_kpi("Satisfacción media", "kpi-satisfaccion", "kpi-sat-det"),
                    ],
                    style={
                        "display": "flex",
                        "flexWrap": "wrap",
                        "gap": "12px",
                        "marginBottom": "12px",
                    },
                ),
                # Fila principal: los dos gráficos explicativos centrales del relato
                html.Div(
                    [
                        html.Div(
                            [dcc.Graph(id="graf-dias", config={"displayModeBar": False})],
                            style={
                                "flex": "1",
                                "minWidth": "420px",
                                "backgroundColor": "#ffffff",
                                "border": f"1px solid {COLOR_BORDE}",
                                "borderRadius": "10px",
                                "padding": "8px 10px 4px 10px",
                            },
                        ),
                        html.Div(
                            [dcc.Graph(id="graf-categorias", config={"displayModeBar": False})],
                            style={
                                "flex": "1.12",
                                "minWidth": "440px",
                                "backgroundColor": "#ffffff",
                                "border": f"1px solid {COLOR_BORDE}",
                                "borderRadius": "10px",
                                "padding": "8px 10px 4px 10px",
                            },
                        ),
                    ],
                    style={
                        "display": "flex",
                        "flexWrap": "wrap",
                        "gap": "12px",
                        "marginBottom": "12px",
                    },
                ),
                # Fila secundaria: soporte de priorización + nota de lectura (mejora de prueba G-13)
                html.Div(
                    [
                        dcc.Graph(id="graf-prioridad", config={"displayModeBar": False}),
                        html.Div(
                            "Cómo leer este gráfico: la línea horizontal dentro de cada caja representa la mediana en horas (no el promedio) y los puntos naranja por encima muestran casos atípicos de atención prolongada, concentrados en fallas de hardware.",
                            style={
                                "fontSize": "12px",
                                "color": COLOR_SUBTEXTO,
                                "backgroundColor": "#f8fafc",
                                "borderTop": f"1px solid {COLOR_BORDE}",
                                "padding": "8px 14px",
                                "borderRadius": "0 0 8px 8px",
                            },
                        ),
                    ],
                    style={
                        "backgroundColor": "#ffffff",
                        "border": f"1px solid {COLOR_BORDE}",
                        "borderRadius": "10px",
                        "padding": "6px 10px 8px 10px",
                        "marginBottom": "10px",
                    },
                ),
                # Pie de transparencia metodológica (Tabla 20)
                html.Div(
                    "Fuente: mesa_ayuda_limpia.csv (datos simulados, período completo 02/01/2025 – 31/12/2025, n = 620 tickets; 13 sin encuesta de satisfacción no imputados). Todas las escalas parten desde cero. Elaborado por Equipo 3 · SIS323 (UNA-Puno) · G-14.",
                    style={
                        "fontSize": "11.5px",
                        "color": "#64748b",
                        "textAlign": "center",
                        "padding": "4px 8px",
                    },
                ),
            ],
            style={"maxWidth": "1340px", "margin": "0 auto"},
        )
    ],
    style={
        "fontFamily": "'Inter', 'Segoe UI', Arial, Helvetica, sans-serif",
        "backgroundColor": COLOR_FONDO,
        "padding": "14px 18px 18px 18px",
        "minHeight": "100vh",
    },
)


# ---------------------------------------------------------------------------
# 3. Interacción (@callback) — Actualiza KPIs, subtítulo y los 3 gráficos
# ---------------------------------------------------------------------------
@callback(
    Output("texto-alcance", "children"),
    Output("kpi-total", "children"),
    Output("kpi-total-det", "children"),
    Output("kpi-lunes", "children"),
    Output("kpi-lunes-det", "children"),
    Output("kpi-mediana", "children"),
    Output("kpi-mediana-det", "children"),
    Output("kpi-satisfaccion", "children"),
    Output("kpi-sat-det", "children"),
    Output("graf-dias", "figure"),
    Output("graf-categorias", "figure"),
    Output("graf-prioridad", "figure"),
    Input("filtro-oficina", "value"),
)
def actualizar(oficina):
    return construir_figuras(oficina)


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", "8050"))
    app.run(debug=False, host="127.0.0.1", port=puerto)
