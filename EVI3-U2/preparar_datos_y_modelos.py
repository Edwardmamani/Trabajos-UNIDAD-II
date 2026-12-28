"""
EVI3-U2 · Pipeline de preparación de datos, modelado predictivo (D–E) y series de tiempo (G)
Dataset: Dataset-reniec_transacciones_limpio.csv (2023–2026, 88,584 registros)
Universidad Nacional del Altiplano – Puno (UNA-Puno) · SIS323 · 2026-II
Equipo 3: Mamani Zapana Edward · Mamani Panca Roger Golber · Gutierrez Arratia Kevin Diego

No modifica el CSV original. Genera artefactos reproducibles en datos_procesados/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "Dataset-reniec_transacciones_limpio.csv"
OUT_DIR = BASE_DIR / "datos_procesados"

MES_MAP = {
    "ENERO": 1,
    "FEBRERO": 2,
    "MARZO": 3,
    "ABRIL": 4,
    "MAYO": 5,
    "JUNIO": 6,
    "JULIO": 7,
    "AGOSTO": 8,
    "SEPTIEMBRE": 9,
    "SETIEMBRE": 9,
    "OCTUBRE": 10,
    "NOVIEMBRE": 11,
    "DICIEMBRE": 12,
    "202607.0": 7,
    "202608.0": 8,
    "202609.0": 9,
}

MES_NOMBRE = {
    1: "ENERO",
    2: "FEBRERO",
    3: "MARZO",
    4: "ABRIL",
    5: "MAYO",
    6: "JUNIO",
    7: "JULIO",
    8: "AGOSTO",
    9: "SEPTIEMBRE",
    10: "OCTUBRE",
    11: "NOVIEMBRE",
    12: "DICIEMBRE",
}


def limpiar_texto(serie: pd.Series) -> tuple[pd.Series, int]:
    """Limpia espacios y repara artefactos de codificación (CP850 ¥ y mojibake Ã\x91)."""
    s = serie.astype(str).str.strip()
    mask_corrupto = s.str.contains("¥|Ã\x91|Ã‘", regex=True, na=False)
    corregidos = int(mask_corrupto.sum())
    s = (
        s.str.replace("¥", "Ñ", regex=False)
        .str.replace("Ã\x91", "Ñ", regex=False)
        .str.replace("Ã‘", "Ñ", regex=False)
    )
    return s, corregidos


def preparar_datos() -> tuple[pd.DataFrame, dict]:
    print("1/4 Cargando y normalizando dataset RENIEC...")
    df = pd.read_csv(RAW_CSV, encoding="utf-8")
    filas_orig = len(df)
    total_tx_orig = int(df["TRANSACCIONES"].sum())

    # Nulos originales antes de rellenar
    nulos_distrito = int(df["DISTRITO"].isna().sum())
    nulos_distrito_2026 = int(df.loc[df["ANIO"] == 2026, "DISTRITO"].isna().sum())

    # Meses numéricos en 2026
    mes_raw = df["MES"].astype(str).str.strip().str.upper()
    meses_numericos_corregidos = int(mes_raw.isin(["202607.0", "202608.0", "202609.0"]).sum())
    df["MES_NUM"] = mes_raw.map(MES_MAP)
    if df["MES_NUM"].isna().any():
        desconocidos = mes_raw[df["MES_NUM"].isna()].unique().tolist()
        raise ValueError(f"Meses no reconocidos: {desconocidos}")
    df["MES_NUM"] = df["MES_NUM"].astype(int)
    df["MES"] = df["MES_NUM"].map(MES_NOMBRE)

    # Fecha mensual (primer día de cada mes)
    df["FECHA"] = pd.to_datetime(
        df["ANIO"].astype(str) + "-" + df["MES_NUM"].astype(str).str.zfill(2) + "-01"
    )

    # Reparación de codificación en columnas de texto
    df["DISTRITO"] = df["DISTRITO"].fillna("NO REPORTADO (2026)")
    total_cod_corregidos = 0
    for col in ["LOCAL", "DEPARTAMENTO", "PROVINCIA", "DISTRITO", "TIPO_TRANSACCION"]:
        df[col], n_fix = limpiar_texto(df[col])
        total_cod_corregidos += n_fix

    # Identificación de ámbito: 25 regiones oficiales presentes en 2023–2024
    regiones_nacionales = sorted(
        df.loc[df["ANIO"].isin([2023, 2024]), "DEPARTAMENTO"].unique().tolist()
    )
    assert len(regiones_nacionales) == 25, f"Se esperaban 25 regiones, se hallaron {len(regiones_nacionales)}"

    df["AMBITO"] = np.where(df["DEPARTAMENTO"].isin(regiones_nacionales), "NACIONAL", "EXTERIOR")
    df["DEPARTAMENTO_GRP"] = np.where(
        df["AMBITO"] == "NACIONAL", df["DEPARTAMENTO"], "EXTERIOR (CONSULADOS)"
    )

    # Construcción de características históricas sin fuga de datos (solo meses pasados)
    df = df.sort_values(["LOCAL", "TIPO_TRANSACCION", "FECHA"]).reset_index(drop=True)
    grp = df.groupby(["LOCAL", "TIPO_TRANSACCION"])["TRANSACCIONES"]
    df["TX_LAG1"] = grp.shift(1)
    # Promedio expansivo excluyendo el mes actual
    df["HIST_PROM"] = grp.transform(lambda s: s.shift(1).expanding().mean())

    # Comprobar invariantes de integridad
    assert len(df) == filas_orig
    assert int(df["TRANSACCIONES"].sum()) == total_tx_orig

    # Guardar dataset normalizado
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "reniec_normalizado.csv", index=False)

    # Resumen de meses presentes y faltantes
    rango_completo = pd.date_range(df["FECHA"].min(), df["FECHA"].max(), freq="MS")
    fechas_obs = set(df["FECHA"].unique())
    meses_faltantes = [d.strftime("%Y-%m") for d in rango_completo if d not in fechas_obs]

    calidad = {
        "filas_totales": filas_orig,
        "total_transacciones": total_tx_orig,
        "locales_unicos": int(df["LOCAL"].nunique()),
        "departamentos_nacionales": len(regiones_nacionales),
        "ciudades_consulados_exterior": int(
            df.loc[df["AMBITO"] == "EXTERIOR", "DEPARTAMENTO"].nunique()
        ),
        "filas_nacional": int((df["AMBITO"] == "NACIONAL").sum()),
        "filas_exterior": int((df["AMBITO"] == "EXTERIOR").sum()),
        "tx_nacional": int(df.loc[df["AMBITO"] == "NACIONAL", "TRANSACCIONES"].sum()),
        "tx_exterior": int(df.loc[df["AMBITO"] == "EXTERIOR", "TRANSACCIONES"].sum()),
        "meses_numericos_corregidos": meses_numericos_corregidos,
        "celdas_codificacion_corregidas": total_cod_corregidos,
        "nulos_distrito_total": nulos_distrito,
        "nulos_distrito_2026": nulos_distrito_2026,
        "rango_fechas_inicio": df["FECHA"].min().strftime("%Y-%m"),
        "rango_fechas_fin": df["FECHA"].max().strftime("%Y-%m"),
        "meses_observados": len(fechas_obs),
        "meses_faltantes_en_rango": meses_faltantes,
        "regiones_nacionales": regiones_nacionales,
    }
    print(
        f"   OK: {filas_orig:,} filas | {total_tx_orig:,} tx | "
        f"{meses_numericos_corregidos:,} meses normalizados | "
        f"{total_cod_corregidos} celdas de texto corregidas."
    )
    return df, calidad


def entrenar_regresion(df: pd.DataFrame) -> dict:
    print("2/4 Entrenando modelos de regresión (Criterio D)...")
    # Subconjunto con rezago histórico disponible (sin fuga de datos)
    dreg = df.dropna(subset=["TX_LAG1", "HIST_PROM"]).copy()
    y = dreg["TRANSACCIONES"].values

    X_cols_full = ["TIPO_TRANSACCION", "AMBITO", "DEPARTAMENTO_GRP", "MES_NUM", "TX_LAG1", "HIST_PROM"]
    idx_train, idx_test = train_test_split(dreg.index, test_size=0.25, random_state=42)

    X_tr, X_te = dreg.loc[idx_train, X_cols_full], dreg.loc[idx_test, X_cols_full]
    y_tr, y_te = dreg.loc[idx_train, "TRANSACCIONES"].values, dreg.loc[idx_test, "TRANSACCIONES"].values

    # Modelo 1: Regresión lineal simple (solo historial inmediato del local/servicio)
    m_simple = LinearRegression()
    m_simple.fit(X_tr[["TX_LAG1"]], y_tr)
    pred_simple = np.clip(m_simple.predict(X_te[["TX_LAG1"]]), 0, None)

    cv_simple_r2 = cross_val_score(
        LinearRegression(), X_tr[["TX_LAG1"]], y_tr, cv=5, scoring="r2"
    )
    cv_simple_rmse = -cross_val_score(
        LinearRegression(), X_tr[["TX_LAG1"]], y_tr, cv=5, scoring="neg_root_mean_squared_error"
    )

    # Modelo 2: Regresión lineal múltiple (historial + tipo de trámite + ámbito + región + mes)
    pre_mult = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["TIPO_TRANSACCION", "AMBITO", "DEPARTAMENTO_GRP"]),
            ("num", StandardScaler(), ["MES_NUM", "TX_LAG1", "HIST_PROM"]),
        ]
    )
    m_mult = Pipeline([("pre", pre_mult), ("lr", LinearRegression())])
    m_mult.fit(X_tr, y_tr)
    pred_mult = np.clip(m_mult.predict(X_te), 0, None)

    cv_mult_r2 = cross_val_score(m_mult, X_tr, y_tr, cv=5, scoring="r2")
    cv_mult_rmse = -cross_val_score(
        m_mult, X_tr, y_tr, cv=5, scoring="neg_root_mean_squared_error"
    )

    # Muestra representativa para gráfico de dispersión reales vs predichos y residuos
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(y_te), size=min(1500, len(y_te)), replace=False)
    residuos_mult = y_te - pred_mult

    resultados_reg = {
        "n_registros_con_historial": int(len(dreg)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "modelos": [
            {
                "nombre": "Regresión lineal simple (solo rezago t-1)",
                "cv_r2_mean": round(float(cv_simple_r2.mean()), 4),
                "cv_r2_std": round(float(cv_simple_r2.std()), 4),
                "cv_rmse_mean": round(float(cv_simple_rmse.mean()), 1),
                "test_r2": round(float(r2_score(y_te, pred_simple)), 4),
                "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, pred_simple))), 1),
                "test_mae": round(float(mean_absolute_error(y_te, pred_simple)), 1),
            },
            {
                "nombre": "Regresión lineal múltiple (historial + servicio + región + mes)",
                "cv_r2_mean": round(float(cv_mult_r2.mean()), 4),
                "cv_r2_std": round(float(cv_mult_r2.std()), 4),
                "cv_rmse_mean": round(float(cv_mult_rmse.mean()), 1),
                "test_r2": round(float(r2_score(y_te, pred_mult)), 4),
                "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, pred_mult))), 1),
                "test_mae": round(float(mean_absolute_error(y_te, pred_mult)), 1),
            },
        ],
        "muestra_test": {
            "y_real": [round(float(v), 1) for v in y_te[sample_idx]],
            "y_pred_mult": [round(float(v), 1) for v in pred_mult[sample_idx]],
            "residuo_mult": [round(float(v), 1) for v in residuos_mult[sample_idx]],
            "tipo": dreg.loc[idx_test, "TIPO_TRANSACCION"].values[sample_idx].tolist(),
        },
        "coef_simple_pendiente": round(float(m_simple.coef_[0]), 4),
        "coef_simple_intercepto": round(float(m_simple.intercept_), 2),
        "residuo_mediana": round(float(np.median(residuos_mult)), 1),
        "residuo_p95_abs": round(float(np.percentile(np.abs(residuos_mult), 95)), 1),
    }
    print(
        f"   OK: Múltiple Test R² = {resultados_reg['modelos'][1]['test_r2']:.4f} | "
        f"RMSE = {resultados_reg['modelos'][1]['test_rmse']:.1f} tx"
    )
    return resultados_reg


def entrenar_clasificacion(df: pd.DataFrame) -> dict:
    print("3/4 Entrenando modelos de clasificación (Criterio E)...")
    dclf = df.dropna(subset=["TX_LAG1", "HIST_PROM"]).copy()

    # Umbral operativo P75 para definir oficina/servicio de ALTA DEMANDA
    # Se usa log1p para TX_LAG1 y HIST_PROM en los modelos lineales/KNN por asimetría fuerte
    dclf["LOG_LAG1"] = np.log1p(dclf["TX_LAG1"])
    dclf["LOG_HIST_PROM"] = np.log1p(dclf["HIST_PROM"])

    # Split estratificado previo al cálculo del umbral P75 para evitar fuga de información
    idx_tr, idx_te = train_test_split(dclf.index, test_size=0.25, random_state=42)
    umbral_p75 = float(np.percentile(dclf.loc[idx_tr, "TRANSACCIONES"], 75))
    dclf["ALTA_DEMANDA"] = (dclf["TRANSACCIONES"] >= umbral_p75).astype(int)

    # Re-estratificar sobre la etiqueta binaria con el mismo umbral fijo de negocio
    features = ["TIPO_TRANSACCION", "AMBITO", "DEPARTAMENTO_GRP", "MES_NUM", "LOG_LAG1", "LOG_HIST_PROM"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        dclf[features], dclf["ALTA_DEMANDA"].values, test_size=0.25, random_state=42, stratify=dclf["ALTA_DEMANDA"].values
    )

    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["TIPO_TRANSACCION", "AMBITO", "DEPARTAMENTO_GRP"]),
            ("num", StandardScaler(), ["MES_NUM", "LOG_LAG1", "LOG_HIST_PROM"]),
        ]
    )

    modelos = {
        "Regresión logística": Pipeline(
            [("pre", pre), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "Árbol de decisión (prof. 5)": Pipeline(
            [("pre", pre), ("clf", DecisionTreeClassifier(max_depth=5, random_state=42))]
        ),
        "KNN (k=9)": Pipeline(
            [("pre", pre), ("clf", KNeighborsClassifier(n_neighbors=9, n_jobs=-1))]
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    resumen_modelos = []
    prob_logreg_te = None

    # Para velocidad en CV con KNN en ~60k filas, usamos una submuestra estratificada fija si > 25k
    if len(X_tr) > 25000:
        X_cv, _, y_cv, _ = train_test_split(X_tr, y_tr, train_size=20000, random_state=42, stratify=y_tr)
    else:
        X_cv, y_cv = X_tr, y_tr

    for nombre, pipe in modelos.items():
        cv_recall = cross_val_score(pipe, X_cv, y_cv, cv=skf, scoring="recall")
        cv_f1 = cross_val_score(pipe, X_cv, y_cv, cv=skf, scoring="f1")
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        cm = confusion_matrix(y_te, pred).tolist()
        resumen_modelos.append(
            {
                "nombre": nombre,
                "cv_recall_mean": round(float(cv_recall.mean()), 4),
                "cv_recall_std": round(float(cv_recall.std()), 4),
                "cv_f1_mean": round(float(cv_f1.mean()), 4),
                "test_accuracy": round(float(accuracy_score(y_te, pred)), 4),
                "test_precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
                "test_recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
                "test_f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
                "confusion_matrix": cm,
            }
        )
        if nombre == "Regresión logística":
            prob_logreg_te = pipe.predict_proba(X_te)[:, 1]

    # Barrido de umbral de decisión para el slider interactivo de Dash (Regresión logística)
    umbrales = []
    for t in np.arange(0.15, 0.86, 0.05):
        t_r = round(float(t), 2)
        p_t = (prob_logreg_te >= t_r).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, p_t).ravel()
        umbrales.append(
            {
                "umbral": t_r,
                "accuracy": round(float(accuracy_score(y_te, p_t)), 4),
                "precision": round(float(precision_score(y_te, p_t, zero_division=0)), 4),
                "recall": round(float(recall_score(y_te, p_t, zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, p_t, zero_division=0)), 4),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    resultados_clf = {
        "umbral_alta_demanda_tx": round(umbral_p75, 1),
        "proporcion_alta_demanda": round(float(dclf["ALTA_DEMANDA"].mean()), 4),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "metrica_principal": "Recall (priorizar detección de oficinas críticas) y F1-score",
        "modelos": resumen_modelos,
        "barrido_umbral_logreg": umbrales,
    }
    mejor = resumen_modelos[0]
    print(
        f"   OK: Umbral P75 = {umbral_p75:.0f} tx | "
        f"LogReg F1 = {mejor['test_f1']:.4f} | Recall = {mejor['test_recall']:.4f}"
    )
    return resultados_clf


def analizar_series_tiempo(df: pd.DataFrame) -> dict:
    print("4/4 Analizando series de tiempo con statsmodels (Criterio G)...")
    # Serie mensual total (observada)
    mensual = (
        df.groupby("FECHA", as_index=True)["TRANSACCIONES"]
        .sum()
        .sort_index()
    )
    rango = pd.date_range(mensual.index.min(), mensual.index.max(), freq="MS")
    serie_obs = mensual.reindex(rango)
    es_observado = ~serie_obs.isna()

    # Interpolación lineal únicamente para regularizar la grilla de seasonal_decompose/Holt-Winters
    serie_reg = serie_obs.interpolate(method="linear")

    # Descomposición aditiva (period=12 sobre 42 slots mensuales)
    desc = seasonal_decompose(serie_reg, model="additive", period=12, extrapolate_trend="freq")

    # Autocorrelación (ACF) sobre la serie regularizada
    nlags = 15
    acf_vals = acf(serie_reg, nlags=nlags, fft=False)

    # Validación con los últimos 3 meses observados (2026-07, 2026-08, 2026-09)
    train_ts = serie_reg.iloc[:-3]
    test_ts = serie_obs.iloc[-3:]

    modelo_val = ExponentialSmoothing(
        train_ts,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(optimized=True)
    pred_val = modelo_val.forecast(3)

    val_mae = float(mean_absolute_error(test_ts.values, pred_val.values))
    val_rmse = float(np.sqrt(mean_squared_error(test_ts.values, pred_val.values)))
    val_mape = float(np.mean(np.abs((test_ts.values - pred_val.values) / test_ts.values)) * 100)

    # Ajuste final para pronóstico de 6 meses (Oct 2026 – Mar 2027)
    modelo_final = ExponentialSmoothing(
        serie_reg,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(optimized=True)
    pron_6m = modelo_final.forecast(6)

    # Índice estacional por mes calendario
    est_por_mes = (
        pd.DataFrame({"mes_num": serie_reg.index.month, "est": desc.seasonal.values})
        .groupby("mes_num")["est"]
        .mean()
    )

    resultados_ts = {
        "metodo": "ExponentialSmoothing (Holt-Winters aditivo con tendencia amortiguada, period=12)",
        "fechas": [d.strftime("%Y-%m-%d") for d in rango],
        "etiquetas": [d.strftime("%Y-%m") for d in rango],
        "valores_observados": [None if pd.isna(v) else int(round(v)) for v in serie_obs.values],
        "valores_regularizados": [int(round(v)) for v in serie_reg.values],
        "es_observado": [bool(x) for x in es_observado.values],
        "tendencia": [round(float(v), 1) for v in desc.trend.values],
        "estacionalidad": [round(float(v), 1) for v in desc.seasonal.values],
        "residuo": [round(float(v), 1) for v in desc.resid.values],
        "acf": {
            "lags": list(range(nlags + 1)),
            "valores": [round(float(v), 4) for v in acf_vals],
            "banda_confianza_95": round(float(1.96 / np.sqrt(len(serie_reg))), 4),
        },
        "estacionalidad_mensual": [
            {"mes_num": int(m), "mes": MES_NOMBRE[int(m)], "efecto": round(float(v), 0)}
            for m, v in est_por_mes.items()
        ],
        "validacion_ultimos_3m": {
            "fechas": [d.strftime("%Y-%m") for d in test_ts.index],
            "reales": [int(round(v)) for v in test_ts.values],
            "pronostico": [int(round(v)) for v in pred_val.values],
            "mae": round(val_mae, 0),
            "rmse": round(val_rmse, 0),
            "mape_pct": round(val_mape, 2),
        },
        "pronostico_6m": {
            "fechas": [d.strftime("%Y-%m") for d in pron_6m.index],
            "valores": [int(round(max(v, 0))) for v in pron_6m.values],
        },
        "nota_metodologica": (
            "Los meses sin reporte en el CSV original (2024-07 a 2024-12 y 2025-10 a 2025-12) "
            "se marcan explícitamente como brechas y se interpolan linealmente solo para habilitar "
            "la descomposición estacional y Holt-Winters. El pronóstico debe interpretarse como referencial."
        ),
    }
    print(
        f"   OK: Validación últimos 3 meses -> MAPE = {val_mape:.2f}% | "
        f"MAE = {val_mae:,.0f} tx"
    )
    return resultados_ts


def main() -> None:
    df, calidad = preparar_datos()
    reg = entrenar_regresion(df)
    clf = entrenar_clasificacion(df)
    ts = analizar_series_tiempo(df)

    metricas = {
        "calidad_datos": calidad,
        "regresion": reg,
        "clasificacion": clf,
    }
    (OUT_DIR / "metricas_modelos.json").write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "serie_tiempo_resultados.json").write_text(
        json.dumps(ts, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nListo. Artefactos guardados en: {OUT_DIR}")


if __name__ == "__main__":
    main()
