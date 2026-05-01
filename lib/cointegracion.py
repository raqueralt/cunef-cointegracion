"""
cointegracion.py
================
Librería pedagógica para el análisis de raíces unitarias y cointegración.
Máster en Finanzas - CUNEF | Datos y Decisiones II

Diseñada para que los alumnos usen UNA función por paso del análisis,
sin necesidad de leer o escribir código complejo.

Funciones principales
---------------------
  graficar_series(df, col1, col2)
  test_raiz_unitaria(serie, nombre)
  test_cointegracion(y, x, nombre_y, nombre_x)
  modelo_ecm(y, x, nombre_y, nombre_x)
  analisis_completo(df, col_y, col_x, nombre_y, nombre_x)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm

# ---------------------------------------------------------------------------
# Paleta de colores CUNEF
# ---------------------------------------------------------------------------
_C1 = "#003366"   # azul oscuro
_C2 = "#E8A020"   # dorado
_C3 = "#CC3333"   # rojo
_FSIZE = (12, 4)


# ===========================================================================
# 1. GRAFICAR SERIES
# ===========================================================================

def graficar_series(df, col1, col2, titulo="Evolución de las series temporales",
                    etiqueta1=None, etiqueta2=None, col_tiempo="anio"):
    """
    Representa las dos series temporales en niveles y en primeras diferencias.

    Parámetros
    ----------
    df          : DataFrame con los datos (debe tener la columna de tiempo)
    col1        : nombre de la columna de la serie dependiente (y)
    col2        : nombre de la columna de la serie independiente (x)
    titulo      : título del gráfico (opcional)
    etiqueta1   : leyenda para col1 (opcional, usa col1 si se omite)
    etiqueta2   : leyenda para col2 (opcional, usa col2 si se omite)
    col_tiempo  : nombre de la columna de años/fechas (por defecto "anio")

    Ejemplo
    -------
    graficar_series(df, "ventas_concesionario", "matriculaciones_espana")
    """
    e1 = etiqueta1 or col1
    e2 = etiqueta2 or col2
    t  = df[col_tiempo].values
    s1 = df[col1].values.astype(float)
    s2 = df[col2].values.astype(float)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(titulo, fontsize=14, fontweight="bold", color=_C1)

    # Niveles - serie 1
    axes[0, 0].plot(t, s1, color=_C1, linewidth=2, marker="o", markersize=4)
    axes[0, 0].set_title(f"{e1} — Niveles", fontsize=11)
    axes[0, 0].set_xlabel("Año"); axes[0, 0].grid(alpha=0.3)
    axes[0, 0].fill_between(t, s1, alpha=0.15, color=_C1)

    # Niveles - serie 2
    axes[0, 1].plot(t, s2, color=_C2, linewidth=2, marker="s", markersize=4)
    axes[0, 1].set_title(f"{e2} — Niveles", fontsize=11)
    axes[0, 1].set_xlabel("Año"); axes[0, 1].grid(alpha=0.3)
    axes[0, 1].fill_between(t, s2, alpha=0.15, color=_C2)

    # Primeras diferencias - serie 1
    d1 = np.diff(s1)
    axes[1, 0].bar(t[1:], d1, color=_C1, alpha=0.7, width=0.6)
    axes[1, 0].axhline(0, color="black", linewidth=0.8)
    axes[1, 0].set_title(f"Δ{e1} — Primera diferencia", fontsize=11)
    axes[1, 0].set_xlabel("Año"); axes[1, 0].grid(alpha=0.3)

    # Primeras diferencias - serie 2
    d2 = np.diff(s2)
    axes[1, 1].bar(t[1:], d2, color=_C2, alpha=0.7, width=0.6)
    axes[1, 1].axhline(0, color="black", linewidth=0.8)
    axes[1, 1].set_title(f"Δ{e2} — Primera diferencia", fontsize=11)
    axes[1, 1].set_xlabel("Año"); axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    print("💡 Observa: ¿las series en niveles tienen tendencia? ¿las diferencias parecen estacionarias?")


# ===========================================================================
# 2. TEST DE RAÍZ UNITARIA (DICKEY-FULLER AUMENTADO)
# ===========================================================================

def test_raiz_unitaria(serie, nombre="Serie", max_lags=2, graficar=True):
    """
    Ejecuta el test ADF (Augmented Dickey-Fuller) en sus TRES especificaciones
    para una serie temporal:
      - Sin constante ni tendencia
      - Con constante
      - Con constante y tendencia lineal

    También aplica el test a la primera diferencia para verificar integración I(1).

    Parámetros
    ----------
    serie    : array, lista o columna de DataFrame con los datos
    nombre   : nombre descriptivo de la serie (para los resultados)
    max_lags : número máximo de retardos (por defecto 2; con n=25 es suficiente)
    graficar : si True, muestra la ACF de la serie y su diferencia

    Devuelve
    --------
    DataFrame con los resultados de los 6 tests (3 en niveles + 3 en diferencias)

    Ejemplo
    -------
    test_raiz_unitaria(df["ventas_concesionario"], "Ventas Concesionario")
    """
    s = np.array(serie, dtype=float)
    ds = np.diff(s)

    especificaciones = [
        ("Sin constante",            "n"),
        ("Con constante",            "c"),
        ("Con constante y tendencia","ct"),
    ]

    filas = []
    for desc, reg in especificaciones:
        # En niveles
        res = adfuller(s,  maxlag=max_lags, regression=reg, autolag="AIC")
        filas.append({
            "Serie"       : nombre,
            "Transformación": "Niveles",
            "Especificación": desc,
            "Estadístico ADF": round(res[0], 4),
            "p-valor"     : round(res[1], 4),
            "Retardos"    : res[2],
            "VC 1%"       : round(res[4]["1%"], 3),
            "VC 5%"       : round(res[4]["5%"], 3),
            "VC 10%"      : round(res[4]["10%"], 3),
            "¿Raíz unitaria?"  : "Sí  ⚠️" if res[1] > 0.05 else "No  ✅",
        })
        # En diferencias
        res_d = adfuller(ds, maxlag=max_lags, regression=reg, autolag="AIC")
        filas.append({
            "Serie"       : f"Δ{nombre}",
            "Transformación": "1ª Diferencia",
            "Especificación": desc,
            "Estadístico ADF": round(res_d[0], 4),
            "p-valor"     : round(res_d[1], 4),
            "Retardos"    : res_d[2],
            "VC 1%"       : round(res_d[4]["1%"], 3),
            "VC 5%"       : round(res_d[4]["5%"], 3),
            "VC 10%"      : round(res_d[4]["10%"], 3),
            "¿Raíz unitaria?"  : "Sí  ⚠️" if res_d[1] > 0.05 else "No  ✅",
        })

    df_res = pd.DataFrame(filas)

    print(f"\n{'='*70}")
    print(f"  TEST DE RAÍZ UNITARIA (ADF) — {nombre}")
    print(f"{'='*70}")
    print("\n📊 Hipótesis nula: La serie TIENE raíz unitaria (es NO estacionaria)")
    print("   → p-valor > 0.05: No rechazamos H₀ → hay raíz unitaria (I(1) o superior)")
    print("   → p-valor ≤ 0.05: Rechazamos H₀ → la serie es estacionaria\n")

    cols_mostrar = ["Transformación", "Especificación",
                    "Estadístico ADF", "p-valor", "VC 5%", "¿Raíz unitaria?"]
    print(df_res[cols_mostrar].to_string(index=False))

    # Conclusión automática
    niveles_no_estacionaria = all(
        row["p-valor"] > 0.05
        for _, row in df_res[df_res["Transformación"] == "Niveles"].iterrows()
    )
    diferencia_estacionaria = all(
        row["p-valor"] <= 0.05
        for _, row in df_res[df_res["Transformación"] == "1ª Diferencia"].iterrows()
    )

    # Contar cuántas especificaciones en niveles no rechazan H₀
    filas_niveles = df_res[df_res["Transformación"] == "Niveles"]
    filas_dif     = df_res[df_res["Transformación"] == "1ª Diferencia"]
    n_noestat_niv = (filas_niveles["p-valor"] > 0.05).sum()
    n_estat_dif   = (filas_dif["p-valor"] <= 0.05).sum()

    print(f"\n{'─'*70}")
    if n_noestat_niv >= 2 and n_estat_dif >= 2:
        print(f"✅ CONCLUSIÓN: '{nombre}' es integrada de orden 1 → I(1)")
        print("   La serie NO es estacionaria en niveles pero SÍ en primera diferencia.")
        print("   (Al menos 2 de 3 especificaciones coinciden en ambas conclusiones)")
    elif n_noestat_niv == 0:
        print(f"ℹ️  CONCLUSIÓN: '{nombre}' parece estacionaria I(0) en todas las especificaciones.")
    else:
        print(f"⚠️  CONCLUSIÓN: Resultados mixtos ({n_noestat_niv}/3 especificaciones → raíz unitaria en niveles).")
        print(f"   Con muestras pequeñas (n≈25), el ADF tiene poca potencia en la especificación")
        print(f"   con tendencia (ct). Las especificaciones sin tendencia o con constante sola")
        print(f"   son más fiables. Si la mayoría apunta a I(1), asume I(1) y continúa.")
    print(f"{'─'*70}\n")

    if graficar:
        _graficar_acf(s, ds, nombre)

    return df_res


def _graficar_acf(serie, dserie, nombre):
    """Gráfica de la función de autocorrelación para diagnosticar raíces unitarias."""
    from statsmodels.graphics.tsaplots import plot_acf
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3))
    plot_acf(serie,  lags=min(10, len(serie)//2 - 1),  ax=ax1, color=_C1, alpha=0.05)
    ax1.set_title(f"ACF — {nombre} (Niveles)", fontsize=10)
    plot_acf(dserie, lags=min(10, len(dserie)//2 - 1), ax=ax2, color=_C2, alpha=0.05)
    ax2.set_title(f"ACF — Δ{nombre} (1ª Diferencia)", fontsize=10)
    plt.tight_layout(); plt.show()
    print("💡 En niveles la ACF decae lentamente → señal de raíz unitaria.")
    print("   En diferencias la ACF cae bruscamente → la diferenciada es estacionaria.\n")


# ===========================================================================
# 3. TEST DE COINTEGRACIÓN (ENGLE-GRANGER)
# ===========================================================================

def test_cointegracion(y, x, nombre_y="Y", nombre_x="X", graficar=True):
    """
    Contrasta la cointegración entre dos series I(1) mediante el método
    de Engle & Granger (1987) en dos pasos:

      Paso 1 — Regresión de largo plazo:  y = α + β·x + ε
      Paso 2 — ADF sobre los residuos ε̂ (test de estacionariedad)

    Si los residuos son I(0), las series están cointegradas.

    Parámetros
    ----------
    y         : array/lista con la serie dependiente
    x         : array/lista con la serie independiente
    nombre_y  : nombre descriptivo de y
    nombre_x  : nombre descriptivo de x
    graficar  : si True, muestra la regresión y los residuos

    Devuelve
    --------
    dict con: alpha, beta, residuos, resultado_adf

    Ejemplo
    -------
    res = test_cointegracion(df["ventas_concesionario"],
                             df["matriculaciones_espana"],
                             "Ventas Concesionario", "Matriculaciones España")
    """
    y = np.array(y, dtype=float)
    x = np.array(x, dtype=float)

    # Paso 1: Regresión de largo plazo
    X_ols = add_constant(x)
    modelo = OLS(y, X_ols).fit()
    alpha  = modelo.params[0]
    beta   = modelo.params[1]
    resid  = modelo.resid

    print(f"\n{'='*70}")
    print(f"  TEST DE COINTEGRACIÓN — Engle & Granger (1987)")
    print(f"  {nombre_y}  ~  {nombre_x}")
    print(f"{'='*70}")

    print(f"\n📐 PASO 1 — Regresión de largo plazo (OLS)")
    print(f"   Modelo:  {nombre_y}  =  α  +  β · {nombre_x}  +  ε")
    print(f"   {'─'*50}")
    print(f"   α  (constante)  = {alpha:>10.4f}")
    print(f"   β  (pendiente)  = {beta:>10.6f}")
    print(f"   R²              = {modelo.rsquared:>10.4f}")
    print(f"   {'─'*50}")
    print(f"   Interpretación: por cada unidad adicional en {nombre_x},")
    print(f"   {nombre_y} cambia en {beta:.6f} unidades (largo plazo).")

    # Paso 2: ADF sobre residuos (sin constante — el vector de cointegración la absorbe)
    adf_res = adfuller(resid, maxlag=2, regression="n", autolag="AIC")
    t_stat  = adf_res[0]
    p_valor = adf_res[1]

    # Valores críticos de MacKinnon para residuos de regresión (con 2 variables)
    # Son más restrictivos que los estándar
    vc_1pct  = -3.75
    vc_5pct  = -3.00
    vc_10pct = -2.63

    print(f"\n📐 PASO 2 — Test ADF sobre los residuos de largo plazo")
    print(f"   H₀: Los residuos tienen raíz unitaria (NO hay cointegración)")
    print(f"   H₁: Los residuos son estacionarios  (HAY cointegración)")
    print(f"   {'─'*50}")
    print(f"   Estadístico ADF  = {t_stat:>8.4f}")
    print(f"   p-valor          = {p_valor:>8.4f}")
    print(f"   Valor crítico 1% = {vc_1pct:>8.3f}")
    print(f"   Valor crítico 5% = {vc_5pct:>8.3f}")
    print(f"   {'─'*50}")

    cointegradas = p_valor <= 0.05 or t_stat < vc_5pct
    print(f"\n{'─'*70}")
    if cointegradas:
        print(f"✅ CONCLUSIÓN: Las series ESTÁN cointegradas (al 5% de significación)")
        print(f"   Los residuos son I(0) → existe una relación de largo plazo estable")
        print(f"   entre {nombre_y} y {nombre_x}.")
    else:
        print(f"❌ CONCLUSIÓN: No se puede rechazar la ausencia de cointegración.")
        print(f"   Considera otras especificaciones o verifica que ambas series son I(1).")
    print(f"{'─'*70}\n")

    if graficar:
        _graficar_cointegracion(y, x, resid, nombre_y, nombre_x, alpha, beta)

    return {"alpha": alpha, "beta": beta, "residuos": resid, "adf": adf_res,
            "cointegradas": cointegradas}


def _graficar_cointegracion(y, x, resid, ny, nx, alpha, beta):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Análisis de cointegración — Engle & Granger", fontsize=12,
                 fontweight="bold", color=_C1)

    # Scatter + recta
    axes[0].scatter(x, y, color=_C1, alpha=0.7, s=50, label="Observaciones")
    x_line = np.linspace(x.min(), x.max(), 100)
    axes[0].plot(x_line, alpha + beta * x_line, color=_C2, lw=2,
                 label=f"y = {alpha:.1f} + {beta:.5f}·x")
    axes[0].set_xlabel(nx); axes[0].set_ylabel(ny)
    axes[0].set_title("Relación de largo plazo"); axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Residuos en el tiempo
    axes[1].plot(resid, color=_C3, lw=1.5, marker="o", markersize=4)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].fill_between(range(len(resid)), resid, alpha=0.2, color=_C3)
    axes[1].set_title("Residuos — Término de corrección de error")
    axes[1].set_xlabel("Observación"); axes[1].grid(alpha=0.3)

    # Histograma de residuos
    axes[2].hist(resid, bins=8, color=_C1, alpha=0.7, edgecolor="white")
    axes[2].set_title("Distribución de los residuos")
    axes[2].set_xlabel("Residuo"); axes[2].grid(alpha=0.3)

    plt.tight_layout(); plt.show()
    print("💡 Si los residuos oscilan alrededor de 0 sin tendencia → son estacionarios → hay cointegración.")


# ===========================================================================
# 4. MODELO DE CORRECCIÓN DE ERROR (ECM)
# ===========================================================================

def modelo_ecm(y, x, nombre_y="Y", nombre_x="X",
               res_largo_plazo=None, graficar=True):
    """
    Estima el Modelo de Corrección de Error (ECM) en dos pasos:

      Paso 1 — Regresión de largo plazo:
                y_t = α + β·x_t + ε_t

      Paso 2 — ECM en diferencias:
                Δy_t = γ·ε̂_{t-1} + δ·Δx_t + u_t

    Donde:
      γ  < 0  →  velocidad de ajuste al equilibrio de largo plazo
      δ       →  efecto de corto plazo (impacto contemporáneo)

    Parámetros
    ----------
    y                : array/lista con la serie dependiente (y_t)
    x                : array/lista con la serie independiente (x_t)
    nombre_y         : nombre descriptivo de y
    nombre_x         : nombre descriptivo de x
    res_largo_plazo  : si ya ejecutaste test_cointegracion(), pasa el resultado
                       para reutilizar los residuos (opcional)
    graficar         : si True, muestra los gráficos de diagnóstico

    Devuelve
    --------
    dict con: gamma, delta, modelo_ecm (objeto statsmodels), residuos_lp

    Ejemplo
    -------
    ecm = modelo_ecm(df["ventas_concesionario"],
                     df["matriculaciones_espana"],
                     "Ventas Concesionario", "Matriculaciones España")
    """
    y = np.array(y, dtype=float)
    x = np.array(x, dtype=float)

    # Paso 1: largo plazo (o reutilizar si ya está calculado)
    if res_largo_plazo is not None:
        alpha = res_largo_plazo["alpha"]
        beta  = res_largo_plazo["beta"]
        resid = res_largo_plazo["residuos"]
    else:
        X_ols = add_constant(x)
        lp    = OLS(y, X_ols).fit()
        alpha = lp.params[0]
        beta  = lp.params[1]
        resid = lp.resid

    # Paso 2: ECM
    dy   = np.diff(y)               # Δy_t
    dx   = np.diff(x)               # Δx_t
    ecm_lag = resid[:-1]            # ε̂_{t-1}

    # Regresores: constante + ε̂_{t-1} + Δx_t
    X_ecm = np.column_stack([ecm_lag, dx])
    X_ecm = add_constant(X_ecm)
    mod   = OLS(dy, X_ecm).fit()

    const_ecm = mod.params[0]
    gamma     = mod.params[1]   # coeficiente ECM
    delta     = mod.params[2]   # efecto corto plazo

    print(f"\n{'='*70}")
    print(f"  MODELO DE CORRECCIÓN DE ERROR (ECM)")
    print(f"  Δ{nombre_y}  ~  ε̂_{{t-1}}  +  Δ{nombre_x}")
    print(f"{'='*70}")

    print(f"\n📐 PASO 1 — Relación de largo plazo")
    print(f"   {nombre_y}_t  =  {alpha:.4f}  +  {beta:.6f} · {nombre_x}_t")

    print(f"\n📐 PASO 2 — Dinámica de corto plazo (ECM)")
    print(f"   Δ{nombre_y}_t  =  {const_ecm:.4f}  +  {gamma:.4f}·ε̂_{{t-1}}"
          f"  +  {delta:.4f}·Δ{nombre_x}_t")
    print(f"\n{'─'*70}")
    print(f"   {'Parámetro':<35} {'Estimación':>10}  {'t-ratio':>8}  {'p-valor':>8}")
    print(f"   {'─'*63}")
    nombres_params = ["Constante", "γ  (velocidad ajuste — ECM)", f"δ  (efecto corto plazo — Δ{nombre_x})"]
    for nom, p, t, pv in zip(nombres_params, mod.params, mod.tvalues, mod.pvalues):
        sig = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.10 else ""))
        print(f"   {nom:<35} {p:>10.4f}  {t:>8.3f}  {pv:>8.4f} {sig}")
    print(f"   {'─'*63}")
    print(f"   R²  =  {mod.rsquared:.4f}  |  R² ajustado  =  {mod.rsquared_adj:.4f}")
    print(f"{'─'*70}")

    # Interpretación automática
    print(f"\n📌 INTERPRETACIÓN")
    print(f"   {'─'*60}")

    if gamma < 0 and mod.pvalues[1] < 0.10:
        pct_ajuste = abs(gamma) * 100
        periodos = round(1 / abs(gamma), 1)
        print(f"   γ = {gamma:.4f}  →  NEGATIVO y significativo ✅")
        print(f"   Cada año se corrige el {pct_ajuste:.1f}% del desequilibrio.")
        print(f"   La vida media de un shock es ≈ {periodos} años.")
    else:
        print(f"   γ = {gamma:.4f}  →  Revisa el signo (debe ser negativo)")

    if mod.pvalues[2] < 0.10:
        print(f"\n   δ = {delta:.4f}  →  Efecto de corto plazo significativo ✅")
        print(f"   Un cambio de 1 unidad en Δ{nombre_x} produce un cambio")
        print(f"   inmediato de {delta:.4f} en Δ{nombre_y}.")
    else:
        print(f"\n   δ = {delta:.4f}  →  Efecto de corto plazo no significativo")

    print(f"{'─'*70}\n")

    if graficar:
        _graficar_ecm(dy, mod.fittedvalues, mod.resid, nombre_y)

    return {"gamma": gamma, "delta": delta, "modelo": mod,
            "residuos_lp": resid, "alpha": alpha, "beta": beta}


def _graficar_ecm(dy_real, dy_pred, resid_ecm, nombre_y):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Diagnóstico del Modelo de Corrección de Error", fontsize=12,
                 fontweight="bold", color=_C1)

    # Real vs ajustado
    axes[0].plot(dy_real, color=_C1, lw=2, label=f"Δ{nombre_y} real", marker="o", markersize=4)
    axes[0].plot(dy_pred, color=_C2, lw=2, label="Ajustado ECM", linestyle="--")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[0].set_title("Real vs. Ajustado"); axes[0].set_xlabel("Observación")

    # Residuos ECM
    axes[1].plot(resid_ecm, color=_C3, lw=1.5, marker="o", markersize=4)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].fill_between(range(len(resid_ecm)), resid_ecm, alpha=0.2, color=_C3)
    axes[1].set_title("Residuos del ECM"); axes[1].set_xlabel("Observación")
    axes[1].grid(alpha=0.3)

    # QQ plot
    from scipy import stats
    stats.probplot(resid_ecm, plot=axes[2])
    axes[2].set_title("QQ-Plot residuos (normalidad)"); axes[2].grid(alpha=0.3)
    axes[2].get_lines()[0].set(color=_C1, alpha=0.7)
    axes[2].get_lines()[1].set(color=_C2)

    plt.tight_layout(); plt.show()
    print("💡 Residuos ECM: deben ser ruido blanco (sin patrón, sin tendencia).")
    print("   QQ-plot: si los puntos siguen la línea diagonal → distribución normal.\n")


# ===========================================================================
# 5. ANÁLISIS COMPLETO (todo en una sola llamada)
# ===========================================================================

def analisis_completo(df, col_y, col_x, nombre_y=None, nombre_x=None,
                      col_tiempo="anio"):
    """
    Ejecuta el análisis completo de cointegración en un solo paso:

      1. Grafica las series en niveles y en diferencias
      2. Test ADF para col_y
      3. Test ADF para col_x
      4. Test de cointegración Engle-Granger
      5. Modelo de corrección de error (ECM)

    Parámetros
    ----------
    df         : DataFrame con todos los datos
    col_y      : nombre de la columna de la variable dependiente
    col_x      : nombre de la columna de la variable independiente
    nombre_y   : nombre para mostrar en resultados (por defecto = col_y)
    nombre_x   : nombre para mostrar en resultados (por defecto = col_x)
    col_tiempo : columna de tiempo (por defecto "anio")

    Devuelve
    --------
    dict con todos los resultados: adf_y, adf_x, cointegracion, ecm

    Ejemplo
    -------
    resultados = analisis_completo(df, "ventas_concesionario",
                                       "matriculaciones_espana",
                                       "Ventas Concesionario",
                                       "Matriculaciones España")
    """
    ny = nombre_y or col_y
    nx = nombre_x or col_x
    y  = df[col_y].values.astype(float)
    x  = df[col_x].values.astype(float)

    _banner("ANÁLISIS DE COINTEGRACIÓN — RESULTADO COMPLETO")

    print(f"\n🔍 Variables analizadas:")
    print(f"   Variable dependiente (Y): {ny}")
    print(f"   Variable independiente (X): {nx}")
    print(f"   Nº de observaciones: {len(y)}")

    # 1. Gráficas
    print(f"\n{'─'*70}")
    print(f"  PASO 1/5 — Visualización de las series")
    print(f"{'─'*70}")
    graficar_series(df, col_y, col_x,
                    etiqueta1=ny, etiqueta2=nx, col_tiempo=col_tiempo)

    # 2. Test ADF — y
    print(f"\n{'─'*70}")
    print(f"  PASO 2/5 — Test de raíz unitaria: {ny}")
    print(f"{'─'*70}")
    adf_y = test_raiz_unitaria(y, ny)

    # 3. Test ADF — x
    print(f"\n{'─'*70}")
    print(f"  PASO 3/5 — Test de raíz unitaria: {nx}")
    print(f"{'─'*70}")
    adf_x = test_raiz_unitaria(x, nx)

    # 4. Cointegración
    print(f"\n{'─'*70}")
    print(f"  PASO 4/5 — Test de cointegración")
    print(f"{'─'*70}")
    res_coint = test_cointegracion(y, x, ny, nx)

    # 5. ECM
    print(f"\n{'─'*70}")
    print(f"  PASO 5/5 — Modelo de corrección de error")
    print(f"{'─'*70}")
    res_ecm = modelo_ecm(y, x, ny, nx, res_largo_plazo=res_coint)

    _banner("ANÁLISIS FINALIZADO")

    return {"adf_y": adf_y, "adf_x": adf_x,
            "cointegracion": res_coint, "ecm": res_ecm}


def _banner(texto):
    largo = 70
    print(f"\n{'#'*largo}")
    print(f"#  {texto.center(largo - 4)}  #")
    print(f"{'#'*largo}")
