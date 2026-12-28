# EVI3-U2 · Dashboard interactivo y presentación narrativa de datos (RENIEC 2023–2026)

**Universidad Nacional del Altiplano – Puno (UNA-Puno)**  
Escuela Profesional de Ingeniería de Sistemas · **Análisis de Datos (SIS323)** · 2026-II  
**Docente:** Fredy Collanqui Martinez  
**Equipo 3:**
- Mamani Zapana Edward (229678)
- Mamani Panca Roger Golber (228917)
- Gutierrez Arratia Kevin Diego (227983)

---

## Resumen del proyecto

Dashboard interactivo construido con **Plotly y Dash** para analizar la demanda mensual de transacciones del **RENIEC** entre abril de 2023 y septiembre de 2026 (**88 584 registros · 51 216 206 transacciones · 2 256 locales**), integrando los cuatro criterios de desempeño de la Unidad II:

- **Criterio D (Regresión):** Regresión lineal múltiple con historial previo (sin fuga de datos) para estimar el volumen mensual por oficina y trámite (**`R²` prueba = `0.9109`**, **`RMSE = 646.3` tx**).
- **Criterio E (Clasificación):** Detección de oficinas de *alta demanda* (`≥ 318 tx/mes`, percentil 75). La **regresión logística** obtiene **`F1 = 0.9187`** y **`Recall = 0.9012`** (umbral `0.50`); al ajustar el umbral interactivo a **`0.35`**, el **`Recall` sube a `0.9373`** reduciendo falsos negativos de `519` a `329`.
- **Criterio F (Dashboard y narración de datos):** 4 pestañas, KPIs dinámicos, filtros con callbacks en vivo (`Año`, `Ámbito`, `Departamento`, `Tipo de transacción`), barras desde cero, color intencional y **Plantilla P-04**.
- **Criterio G (Herramienta avanzada — Series de tiempo):** Descomposición aditiva, autocorrelación (ACF) y pronóstico *Holt-Winters* amortiguado con `statsmodels` (**`MAPE = 4.84 %`** validado en jul–sep 2026), señalando explícitamente los 9 meses sin reporte.

---

## Documentos entregables

- [`FORMATO_RU2_Rubrica_EVI3-U2.docx`](FORMATO_RU2_Rubrica_EVI3-U2.docx) — Rúbrica RU2 (Parte A completada + Parte B).
- [`P04_Guion_Narracion_Datos.docx`](P04_Guion_Narracion_Datos.docx) — Plantilla P-04 (guion de narración de datos y revisión de honestidad visual).
- [`capturas/`](capturas/) — Capturas PNG de respaldo de los gráficos principales.

### Vista previa

![Ranking regional RENIEC con Lima y Puno destacados](capturas/02_ranking_regiones.png)
![Serie de tiempo mensual y pronóstico a 6 meses](capturas/06_serie_tiempo_pronostico.png)

---

## Reproducibilidad (ejecución local)

```bash
cd EVI3-U2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Regenera los datos normalizados, modelos D–E y resultados de series de tiempo G
python preparar_datos_y_modelos.py

# 2. Inicia el dashboard interactivo en http://127.0.0.1:8050
python app_dashboard_reniec.py
```

## Estructura de archivos

```text
EVI3-U2/
├── Dataset-reniec_transacciones_limpio.csv   # Dataset fuente (sin modificar)
├── preparar_datos_y_modelos.py               # Limpieza + modelos D–E + series G
├── app_dashboard_reniec.py                   # Dashboard interactivo Plotly + Dash
├── requirements.txt                          # Dependencias de Python
├── datos_procesados/
│   ├── metricas_modelos.json                 # Métricas D, E y diagnóstico de calidad
│   └── serie_tiempo_resultados.json          # Resultados statsmodels (G)
├── capturas/                                 # 6 gráficos PNG de respaldo
├── P04_Guion_Narracion_Datos.docx            # Plantilla P-04 oficial
├── FORMATO_RU2_Rubrica_EVI3-U2.docx          # Rúbrica RU2 (Parte A y B)
└── README.md
```
