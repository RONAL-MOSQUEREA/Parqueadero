#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Actividad didáctica 2-M4 - Solución de un problema de parqueaderos
Centro comercial Supercentro: cajeros de pago modelados como colas M/M/1.

Qué hace este script (todo reproducible con una semilla):
  1. Genera el flujo de usuarios de cada cajero (4 tipos de usuario).
  2. Simula cada cajero como una cola FIFO de un servidor.
  3. Detecta el estado estable con el método de Welch (promedio sobre réplicas).
  4. Define el número de réplicas por precisión del intervalo de confianza.
  5. Calcula las estadísticas de los puntos A, B, C, D y E del enunciado.
  6. Guarda tablas (CSV/JSON) y gráficas (PNG) en las carpetas results/ y figures/.

Uso:
    python simulacion_parqueadero.py              # corrida completa
    python simulacion_parqueadero.py --rapido     # corrida corta de prueba
"""
import argparse
import heapq
import json
import math
import os
from collections import deque

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# 1. PARÁMETROS DEL ENUNCIADO
# ----------------------------------------------------------------------------
TIPOS = ("Rápido", "Normal", "Lento", "Muy lento")
MEDIA_SERVICIO = np.array([1.0, 3.0, 4.0, 6.0])   # minutos, exponencial de uso del servicio
MEDIA_LLEGADA = np.array([3.0, 3.0, 5.0, 7.0])    # minutos, media de llegada
# 25 % rápidos, 20 % normales; el 55 % restante se reparte en partes iguales
# entre lentos y muy lentos (SUPUESTO: el enunciado no da el reparto).
PROB = np.array([0.25, 0.20, 0.275, 0.275])
N_CAJEROS = 3

E_S = float(PROB @ MEDIA_SERVICIO)   # tiempo medio de servicio de un usuario cualquiera
E_A = float(PROB @ MEDIA_LLEGADA)    # tiempo medio entre llegadas a un cajero

# Criterios de decisión para el punto C (se fijan ANTES de ver los resultados)
CRIT_WQ_MAX = 5.0       # espera media en fila <= 5 min
CRIT_P10_MAX = 0.10     # a lo sumo 10 % de usuarios espera más de 10 min
CRIT_UTIL_MAX = 0.85    # utilización por cajero <= 85 %

ESCENARIOS = {
    "S0": ("3 cajeros, filas independientes (actual)", "indep", 3),
    "S1": ("4 cajeros, filas independientes", "indep", 4),
    "S2": ("5 cajeros, filas independientes", "indep", 5),
    "S3": ("3 cajeros, fila única", "unica", 3),
    "S4": ("4 cajeros, fila única", "unica", 4),
}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
})
COLORES = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


# ----------------------------------------------------------------------------
# 2. GENERACIÓN DE FLUJOS Y MOTORES DE COLAS
# ----------------------------------------------------------------------------
def generar_flujo(rng, n):
    """n usuarios de un cajero: tipo, instante de llegada y tiempo de servicio.
    El tipo fija la media del tiempo entre llegadas previo y la del servicio."""
    tipos = rng.choice(4, size=n, p=PROB)
    llegada = np.cumsum(rng.exponential(MEDIA_LLEGADA[tipos]))
    servicio = rng.exponential(MEDIA_SERVICIO[tipos])
    return tipos, llegada, servicio


def cola_fifo(llegada, servicio):
    """Cola FIFO de un servidor (recursión de Lindley). Devuelve inicio y salida."""
    n = len(llegada)
    inicio = np.empty(n)
    salida = np.empty(n)
    libre = 0.0
    for i, (a, s) in enumerate(zip(llegada.tolist(), servicio.tolist())):
        t = a if a > libre else libre
        inicio[i] = t
        libre = t + s
        salida[i] = libre
    return inicio, salida


def cola_multiservidor(llegada, servicio, c):
    """Fila única FIFO con c servidores idénticos (llegadas ordenadas)."""
    n = len(llegada)
    inicio = np.empty(n)
    salida = np.empty(n)
    libres = [0.0] * c
    heapq.heapify(libres)
    for i, (a, s) in enumerate(zip(llegada.tolist(), servicio.tolist())):
        t_libre = heapq.heappop(libres)
        t = a if a > t_libre else t_libre
        inicio[i] = t
        salida[i] = t + s
        heapq.heappush(libres, t + s)
    return inicio, salida


def simular_eventos(llegada, servicio, c):
    """Motor de eventos discretos (lista de eventos + fila explícita).
    Implementación independiente, usada para VERIFICAR las anteriores."""
    n = len(llegada)
    inicio = np.full(n, np.nan)
    salida = np.full(n, np.nan)
    eventos = [(float(t), 1, i) for i, t in enumerate(llegada)]  # 1 = llegada, 0 = salida
    heapq.heapify(eventos)
    fila = deque()
    ocupados = 0
    while eventos:
        t, tipo, i = heapq.heappop(eventos)
        if tipo == 1:
            if ocupados < c:
                ocupados += 1
                inicio[i] = t
                salida[i] = t + servicio[i]
                heapq.heappush(eventos, (salida[i], 0, i))
            else:
                fila.append(i)
        else:
            if fila:
                j = fila.popleft()
                inicio[j] = t
                salida[j] = t + servicio[j]
                heapq.heappush(eventos, (salida[j], 0, j))
            else:
                ocupados -= 1
    return inicio, salida


# ----------------------------------------------------------------------------
# 3. ESTADÍSTICAS
# ----------------------------------------------------------------------------
def ic95(x):
    """Media e intervalo de confianza t del 95 % (semiancho)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, float("nan")
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return m, h


def resumir(espera, servicio, tipos, span, c):
    """Métricas de un conjunto de usuarios observados durante 'span' minutos
    en un sistema con c servidores."""
    n = len(espera)
    if n == 0:
        return None
    sistema = espera + servicio
    lam = n / span
    cnt = np.bincount(tipos, minlength=4)
    with np.errstate(invalid="ignore", divide="ignore"):
        wq_t = np.bincount(tipos, weights=espera, minlength=4) / cnt
        w_t = np.bincount(tipos, weights=sistema, minlength=4) / cnt
    d = {
        "n": n,
        "S": servicio.mean(),                 # tiempo medio de atención (servicio)
        "Wq": espera.mean(),                  # espera media en fila
        "W": sistema.mean(),                  # tiempo medio en el sistema
        "util": servicio.sum() / (span * c),  # utilización por servidor
        "Lq": lam * espera.mean(),            # Little
        "L": lam * sistema.mean(),            # Little
        "p_espera": float((espera > 1e-12).mean()),
        "p_wq10": float((espera > 10).mean()),
        "lam_h": lam * 60,
        "span_h": span / 60,
    }
    for k in range(4):
        d[f"n_{k}"] = int(cnt[k])
        d[f"Wq_{k}"] = wq_t[k]
        d[f"W_{k}"] = w_t[k]
    return d


def ventana(llegada, t0, t1):
    return (llegada >= t0) & (llegada <= t1)


# ----------------------------------------------------------------------------
# 4. UNA RÉPLICA
# ----------------------------------------------------------------------------
def generar_replica(ss, n):
    """Tres flujos independientes (uno por cajero) a partir de una SeedSequence."""
    hijos = ss.spawn(N_CAJEROS + 1)
    flujos = []
    for k in range(N_CAJEROS):
        rng = np.random.default_rng(hijos[k])
        tipos, llegada, servicio = generar_flujo(rng, n)
        inicio, salida = cola_fifo(llegada, servicio)
        flujos.append({"tipos": tipos, "llegada": llegada, "servicio": servicio,
                       "inicio": inicio, "salida": salida})
    rng_ruteo = np.random.default_rng(hijos[-1])
    t_fin = min(f["llegada"][-1] for f in flujos)
    return flujos, rng_ruteo, t_fin


def analizar_base(flujos, t0, t_fin):
    """Métricas por cajero del modelo del enunciado (3 colas M/M/1 independientes)."""
    filas = []
    for k, f in enumerate(flujos):
        m = ventana(f["llegada"], t0, t_fin)
        esp = (f["inicio"] - f["llegada"])[m]
        d = resumir(esp, f["servicio"][m], f["tipos"][m], t_fin - t0, 1)
        d["cajero"] = k + 1
        filas.append(d)
    return filas


def analizar_escenarios(flujos, rng_ruteo, t0, t_fin):
    """Compara los escenarios con números aleatorios comunes: la demanda total
    es la suma de los tres flujos del modelo base, reasignada según la política."""
    tipos = np.concatenate([f["tipos"] for f in flujos])
    llegada = np.concatenate([f["llegada"] for f in flujos])
    servicio = np.concatenate([f["servicio"] for f in flujos])
    orden = np.argsort(llegada, kind="stable")
    tipos, llegada, servicio = tipos[orden], llegada[orden], servicio[orden]
    sel = llegada <= t_fin
    tipos, llegada, servicio = tipos[sel], llegada[sel], servicio[sel]
    destino_u = rng_ruteo.random(len(llegada))   # misma aleatoriedad de ruteo en S1 y S2
    span = t_fin - t0
    resultados = {}
    for clave, (_, politica, c) in ESCENARIOS.items():
        espera = np.empty(len(llegada))
        util_cola = []
        if clave == "S0":
            # modelo del enunciado: cada usuario se queda en el cajero de su flujo
            espera_l, serv_l, tip_l, util_cola = [], [], [], []
            for f in flujos:
                m = f["llegada"] <= t_fin
                e = (f["inicio"] - f["llegada"])[m]
                w = ventana(f["llegada"][m], t0, t_fin)
                espera_l.append(e[w]); serv_l.append(f["servicio"][m][w]); tip_l.append(f["tipos"][m][w])
                util_cola.append(f["servicio"][m][w].sum() / span)
            esp_v, ser_v, tip_v = map(np.concatenate, (espera_l, serv_l, tip_l))
            d = resumir(esp_v, ser_v, tip_v, span, 3)
        elif politica == "indep":
            cola = np.minimum((destino_u * c).astype(int), c - 1)   # elección al azar de la fila
            for q in range(c):
                idx = np.where(cola == q)[0]
                ini, _ = cola_fifo(llegada[idx], servicio[idx])
                espera[idx] = ini - llegada[idx]
            w = ventana(llegada, t0, t_fin)
            d = resumir(espera[w], servicio[w], tipos[w], span, c)
            for q in range(c):
                mq = w & (cola == q)
                util_cola.append(servicio[mq].sum() / span)
        else:  # fila única
            ini, _ = cola_multiservidor(llegada, servicio, c)
            espera = ini - llegada
            w = ventana(llegada, t0, t_fin)
            d = resumir(espera[w], servicio[w], tipos[w], span, c)
            util_cola = [d["util"]]
        d["util_max"] = max(util_cola)
        resultados[clave] = d
    return resultados


# ----------------------------------------------------------------------------
# 5. ESTADO ESTABLE (WELCH) Y NÚMERO DE RÉPLICAS
# ----------------------------------------------------------------------------
def welch(serie_media, w):
    """Promedio móvil de Welch (ventana centrada que crece al inicio)."""
    n = len(serie_media)
    ma = np.empty(n)
    for i in range(n):
        h = min(i, w)
        ma[i] = serie_media[i - h: i + h + 1].mean()
    return ma


def detectar_calentamiento(ma, tol, frac=0.5):
    meseta = ma[int(len(ma) * (1 - frac)):].mean()
    fuera = np.where(np.abs(ma - meseta) > tol * meseta)[0]
    k0 = 0 if len(fuera) == 0 else int(fuera[-1]) + 1
    return k0, meseta


def piloto(semilla, n_rep, n_clientes):
    """Réplicas piloto: espera por cliente y por cajero (para Welch)."""
    raices = np.random.SeedSequence(semilla).spawn(n_rep)
    series = np.empty((n_rep * N_CAJEROS, n_clientes))
    flujos_rep = []
    for r, ss in enumerate(raices):
        flujos, _, t_fin = generar_replica(ss, n_clientes)
        flujos_rep.append((flujos, t_fin))
        for k, f in enumerate(flujos):
            series[r * N_CAJEROS + k] = f["inicio"] - f["llegada"]
    return series, flujos_rep


# ----------------------------------------------------------------------------
# 6. VERIFICACIÓN, CALIBRACIÓN Y VALIDACIÓN (punto D)
# ----------------------------------------------------------------------------
def erlang_c_wq(lam, mu, c):
    a = lam / mu
    rho = a / c
    suma = sum(a ** k / math.factorial(k) for k in range(c))
    cola = a ** c / (math.factorial(c) * (1 - rho))
    pc = cola / (suma + cola)
    return pc / (c * mu - lam)


def simular_mmc(semilla, lam, mu, c, n, r, k0):
    """M/M/c con llegadas y servicios exponenciales puros (para validar)."""
    wq = []
    for ss in np.random.SeedSequence(semilla).spawn(r):
        rng = np.random.default_rng(ss)
        llegada = np.cumsum(rng.exponential(1 / lam, n))
        servicio = rng.exponential(1 / mu, n)
        ini, _ = cola_fifo(llegada, servicio) if c == 1 else cola_multiservidor(llegada, servicio, c)
        wq.append((ini - llegada)[k0:].mean())
    return ic95(wq)


def verificar_codigo(semilla):
    """Pruebas de verificación. Devuelve lista (nombre, aprobada, detalle)."""
    res = []
    # (a) ejemplo calculado a mano
    ini, sal = cola_fifo(np.array([0., 1., 2.]), np.array([3., 3., 3.]))
    ok = np.allclose(ini, [0, 3, 6]) and np.allclose(sal, [3, 6, 9])
    res.append(("Ejemplo manual (3 usuarios, servicio 3 min)", ok, f"inicio={ini.tolist()}, salida={sal.tolist()}"))
    # (b) invariantes sobre una corrida real
    rng = np.random.default_rng(semilla)
    tipos, ll, sv = generar_flujo(rng, 5000)
    ini, sal = cola_fifo(ll, sv)
    inv = (np.all(ini >= ll - 1e-12) and np.all(np.diff(sal) > 0)
           and np.allclose(sal - ini, sv) and ini[0] == ll[0])
    res.append(("Invariantes FIFO (sin esperas negativas, salidas ordenadas, salida-inicio=servicio)", bool(inv), "5000 usuarios"))
    # (c) motor de eventos vs recursión, c = 1 y c = 3
    ini_e, sal_e = simular_eventos(ll, sv, 1)
    res.append(("Motor de eventos = recursión de Lindley (c=1)", bool(np.allclose(sal, sal_e)), f"dif. máx={np.abs(sal - sal_e).max():.2e}"))
    ini3, sal3 = cola_multiservidor(ll, sv, 3)
    ini3e, sal3e = simular_eventos(ll, sv, 3)
    res.append(("Motor de eventos = cola de c servidores (c=3)", bool(np.allclose(sal3, sal3e)), f"dif. máx={np.abs(sal3 - sal3e).max():.2e}"))
    # (d) reproducibilidad
    a = generar_flujo(np.random.default_rng(semilla), 100)[1]
    b = generar_flujo(np.random.default_rng(semilla), 100)[1]
    res.append(("Reproducibilidad con la misma semilla", bool(np.array_equal(a, b)), "100 llegadas idénticas"))
    return res


def calibrar_generadores(semilla, n=1_000_000):
    """Compara los generadores con los valores teóricos (calibración)."""
    rng = np.random.default_rng(semilla)
    tipos, ll, sv = generar_flujo(rng, n)
    gaps = np.diff(np.concatenate([[0.0], ll]))
    cal = {
        "n": n,
        "prop_sim": (np.bincount(tipos, minlength=4) / n).tolist(),
        "prop_teo": PROB.tolist(),
        "E_S_sim": float(sv.mean()), "E_S_teo": E_S,
        "E_A_sim": float(gaps.mean()), "E_A_teo": E_A,
    }
    cal["serv_muestra"] = sv[:200_000]
    return cal


# ----------------------------------------------------------------------------
# 7. GRÁFICAS
# ----------------------------------------------------------------------------
def fig_welch(serie_media, ma, k0, meseta, tol, ruta):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(serie_media, color="#bbbbbb", lw=0.7, label="Promedio entre réplicas y cajeros")
    ax.plot(ma, color=COLORES[0], lw=2, label="Promedio móvil de Welch")
    ax.axhline(meseta, color="k", ls=":", lw=1, label=f"Meseta ≈ {meseta:.1f} min")
    ax.axhspan(meseta * (1 - tol), meseta * (1 + tol), color="green", alpha=0.08, label=f"Banda ±{int(tol*100)} %")
    ax.axvline(k0, color=COLORES[3], ls="--", lw=1.5, label=f"Calentamiento = {k0} usuarios")
    ax.set_xlabel("Índice del usuario atendido en el cajero")
    ax.set_ylabel("Espera media en fila (min)")
    ax.set_title("Identificación del estado estable (método de Welch)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(ruta); plt.close(fig)


def fig_cajeros(df_caj, ruta):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4))
    x = np.arange(3)
    for ax, (col, tit) in zip(axs, [("S", "Tiempo de atención (servicio)"), ("W", "Tiempo en el sistema (espera + servicio)")]):
        medias, hs = [], []
        for k in range(1, 4):
            m, h = ic95(df_caj[df_caj.cajero == k][col])
            medias.append(m); hs.append(h)
        ax.bar(x, medias, yerr=hs, capsize=5, color=COLORES[:3], alpha=0.85)
        for xi, m in zip(x, medias):
            ax.text(xi, m * 0.5, f"{m:.2f}", ha="center", color="white", fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([f"Cajero {k}" for k in range(1, 4)])
        ax.set_ylabel("minutos"); ax.set_title(tit, fontsize=10)
    fig.suptitle("Tiempo promedio por cajero (media de réplicas e IC 95 %)")
    fig.tight_layout(); fig.savefig(ruta); plt.close(fig)


def fig_tipos(df_caj, ruta):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ancho = 0.2
    x = np.arange(4)
    for k in range(1, 4):
        sub = df_caj[df_caj.cajero == k]
        medias = [sub[f"n_{t}"].mean() for t in range(4)]
        hs = [ic95(sub[f"n_{t}"])[1] for t in range(4)]
        ax.bar(x + (k - 2) * ancho, medias, ancho, yerr=hs, capsize=3, label=f"Cajero {k}", color=COLORES[k - 1])
    ax.set_xticks(x); ax.set_xticklabels(TIPOS)
    ax.set_ylabel("Usuarios atendidos por réplica")
    ax.set_title("Usuarios de cada tipo atendidos por cajero")
    ax.legend()
    fig.tight_layout(); fig.savefig(ruta); plt.close(fig)


def fig_escenarios(df_esc, ruta):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    claves = list(ESCENARIOS)
    x = np.arange(len(claves))
    cfg = [("Wq", "Espera media en fila (min)", CRIT_WQ_MAX),
           ("p_wq10", "P(espera > 10 min)", CRIT_P10_MAX),
           ("util_max", "Utilización máxima por cajero", CRIT_UTIL_MAX)]
    for ax, (col, tit, lim) in zip(axs, cfg):
        medias = [ic95(df_esc[df_esc.escenario == c][col])[0] for c in claves]
        hs = [ic95(df_esc[df_esc.escenario == c][col])[1] for c in claves]
        cols = [COLORES[2] if m <= lim else COLORES[3] for m in medias]
        ax.bar(x, medias, yerr=hs, capsize=4, color=cols, alpha=0.85)
        ax.axhline(lim, color="k", ls="--", lw=1.2, label=f"Criterio = {lim:g}")
        ax.set_ylim(0, max(max(medias) * 1.15, lim * 1.35))
        ax.set_xticks(x); ax.set_xticklabels(claves); ax.set_title(tit, fontsize=10); ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Comparación de escenarios (verde = cumple el criterio)")
    fig.tight_layout(); fig.savefig(ruta); plt.close(fig)


def fig_proceso(ruta):
    """Diagrama del proceso de verificación, calibración y validación."""
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    cajas = [
        ("1. Modelo\nconceptual\n4 tipos, M/M/1\n3 cajeros", "#dbe9f6"),
        ("2. Verificación\n¿el código hace lo\nque dice?\nPruebas y 2º motor", "#fde9c9"),
        ("3. Calibración\n¿los generadores\nreproducen los\nparámetros?", "#d9f0d3"),
        ("4. Validación\n¿coincide con la\nteoría M/M/1 y\nM/M/c?", "#f6d7d7"),
        ("5. Uso del modelo\nWelch, réplicas,\nescenarios", "#e6dcf0"),
    ]
    w, h, sep = 0.16, 0.5, 0.04
    for i, (t, c) in enumerate(cajas):
        x0 = 0.02 + i * (w + sep)
        ax.add_patch(plt.Rectangle((x0, 0.25), w, h, fc=c, ec="#444", lw=1.2, transform=ax.transAxes))
        ax.text(x0 + w / 2, 0.5, t, ha="center", va="center", fontsize=9, transform=ax.transAxes)
        if i < len(cajas) - 1:
            ax.annotate("", xy=(x0 + w + sep, 0.5), xytext=(x0 + w, 0.5), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.12, 0.2), xytext=(0.88, 0.2), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", lw=1, ls="--", color="#666"))
    ax.text(0.5, 0.1, "Si una etapa falla se corrige el modelo o el código y se repite desde la etapa 2",
            ha="center", fontsize=9, style="italic", transform=ax.transAxes)
    ax.set_title("Proceso de verificación, calibración y validación del modelo", fontsize=11)
    fig.tight_layout(); fig.savefig(ruta); plt.close(fig)


def fig_validacion(cal, val_mm1, val_mmc, ruta):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    # (a) calibración: histograma del servicio vs densidad teórica
    ax = axs[0]
    sv = cal["serv_muestra"]
    ax.hist(sv, bins=80, range=(0, 30), density=True, color="#9ecae1", label="Simulado")
    xs = np.linspace(0.01, 30, 400)
    pdf = sum(p / m * np.exp(-xs / m) for p, m in zip(PROB, MEDIA_SERVICIO))
    ax.plot(xs, pdf, "k", lw=1.8, label="Densidad teórica")
    ax.set_yscale("log"); ax.set_xlabel("Tiempo de servicio (min)"); ax.set_title("(a) Calibración del servicio", fontsize=10)
    ax.legend(fontsize=8)
    # (b) validación M/M/1: barrido de rho
    ax = axs[1]
    rhos = [v["rho"] for v in val_mm1]
    ax.plot(rhos, [v["wq_teo"] for v in val_mm1], "k-", label="Teoría M/M/1")
    ax.errorbar(rhos, [v["wq_sim"] for v in val_mm1], yerr=[v["wq_h"] for v in val_mm1], fmt="o", color=COLORES[3],
                capsize=3, label="Simulación (IC 95 %)")
    ax.set_xlabel("Utilización ρ"); ax.set_ylabel("Wq (min)"); ax.set_title("(b) Validación M/M/1", fontsize=10); ax.legend(fontsize=8)
    # (c) validación M/M/c
    ax = axs[2]
    et = [f"c={v['c']}" for v in val_mmc]
    x = np.arange(len(val_mmc))
    ax.bar(x - 0.18, [v["wq_teo"] for v in val_mmc], 0.36, color="#999999", label="Teoría (Erlang C)")
    ax.bar(x + 0.18, [v["wq_sim"] for v in val_mmc], 0.36, yerr=[v["wq_h"] for v in val_mmc], capsize=3, color=COLORES[0],
           label="Simulación")
    ax.set_xticks(x); ax.set_xticklabels(et); ax.set_ylabel("Wq (min)")
    ax.set_title("(c) Validación M/M/c (fila única)", fontsize=10); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ruta); plt.close(fig)


def fig_antes_despues(series_t, t0_min, t_fin, df_ant, df_des, ruta, horas_zoom=60):
    """Antes/después de eliminar el transitorio. series_t: (llegadas, esperas) de cada réplica y cajero."""
    ancho = 30.0
    bordes = np.arange(0, t_fin + ancho, ancho)
    sumas = np.zeros(len(bordes) - 1); cuentas = np.zeros(len(bordes) - 1)
    for ll, esp in series_t:
        idx = np.digitize(ll, bordes) - 1
        ok = (idx >= 0) & (idx < len(sumas))
        np.add.at(sumas, idx[ok], esp[ok]); np.add.at(cuentas, idx[ok], 1)
    horas = (bordes[:-1] + ancho / 2) / 60
    prom = sumas / np.maximum(cuentas, 1)
    despues = horas * 60 >= t0_min
    cum_antes = np.cumsum(sumas) / np.cumsum(cuentas)
    cum_des = np.cumsum(np.where(despues, sumas, 0)) / np.maximum(np.cumsum(np.where(despues, cuentas, 0)), 1)
    meseta = sumas[despues].sum() / cuentas[despues].sum()
    zoom = horas <= horas_zoom
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    ax = axs[0]
    ax.plot(horas[zoom], prom[zoom], color="#9ecae1", lw=1, label="Media por 30 min")
    ax.plot(horas[zoom], cum_antes[zoom], color=COLORES[0], lw=2.2, label="Media acumulada")
    ax.axvspan(0, t0_min / 60, color=COLORES[3], alpha=0.12, label="Transitorio")
    ax.axhline(meseta, color="k", ls=":", lw=1)
    ax.set_title("ANTES: con estado transitorio", fontsize=10); ax.set_xlabel("Horas desde la apertura (hora de llegada)")
    ax.set_ylabel("Espera en fila (min)"); ax.legend(fontsize=8, loc="lower right")
    ax = axs[1]
    m2 = zoom & despues
    ax.plot(horas[m2], prom[m2], color="#a1d99b", lw=1, label="Media por 30 min")
    ax.plot(horas[m2], cum_des[m2], color=COLORES[2], lw=2.2, label="Media acumulada")
    ax.axhline(meseta, color="k", ls=":", lw=1, label=f"Media estable = {meseta:.1f} min")
    ax.set_ylim(axs[0].get_ylim()); ax.set_xlim(axs[0].get_xlim())
    ax.set_title("DESPUÉS: transitorio eliminado", fontsize=10)
    ax.set_xlabel("Horas desde la apertura (hora de llegada)"); ax.legend(fontsize=8, loc="lower right")
    ax = axs[2]
    nombres = ["Espera\nWq (min)", "Sistema\nW (min)", "P(espera\n>10 min) x10"]
    x = np.arange(3)
    a = [df_ant["Wq"].mean(), df_ant["W"].mean(), df_ant["p_wq10"].mean() * 10]
    d = [df_des["Wq"].mean(), df_des["W"].mean(), df_des["p_wq10"].mean() * 10]
    ax.bar(x - 0.18, a, 0.36, color=COLORES[0], label="Antes")
    ax.bar(x + 0.18, d, 0.36, color=COLORES[2], label="Después")
    ax.set_xticks(x); ax.set_xticklabels(nombres, fontsize=8); ax.set_title("Promedios de toda la corrida", fontsize=10); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ruta); plt.close(fig)


# ----------------------------------------------------------------------------
# 8. PROGRAMA PRINCIPAL
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Simulación de cajeros de parqueadero (M/M/1)")
    ap.add_argument("--semilla", type=int, default=20261125)
    ap.add_argument("--n_clientes", type=int, default=3000, help="usuarios por cajero y réplica")
    ap.add_argument("--piloto", type=int, default=100, help="réplicas piloto para Welch")
    ap.add_argument("--ventana_welch", type=int, default=100)
    ap.add_argument("--tol", type=float, default=0.10, help="banda relativa de la meseta")
    ap.add_argument("--margen", type=float, default=2.0, help="factor de seguridad sobre el calentamiento detectado")
    ap.add_argument("--rapido", action="store_true", help="corrida corta de prueba")
    ap.add_argument("--salida", default=".")
    args = ap.parse_args()
    if args.rapido:
        args.n_clientes, args.piloto = 1000, 20
    res_dir = os.path.join(args.salida, "results")
    fig_dir = os.path.join(args.salida, "figures")
    os.makedirs(res_dir, exist_ok=True); os.makedirs(fig_dir, exist_ok=True)
    resumen = {"semilla": args.semilla, "E_S": E_S, "E_A": E_A,
               "rho_teorico": E_S / E_A, "n_clientes": args.n_clientes}

    # --- Estado estable (Welch) ------------------------------------------------
    print("[1/6] Piloto y método de Welch ...")
    series, flujos_piloto = piloto(args.semilla, args.piloto, args.n_clientes)
    media_series = series.mean(axis=0)
    ma = welch(media_series, args.ventana_welch)
    k0, meseta = detectar_calentamiento(ma, args.tol)
    k0_detectado = int(math.ceil(k0 / 10) * 10)
    k0 = int(math.ceil(k0_detectado * args.margen / 10) * 10)
    t0 = k0 * E_A
    fig_welch(media_series, ma, k0, meseta, args.tol, os.path.join(fig_dir, "fig1_welch.png"))
    resumen.update({"k0": k0, "k0_detectado": k0_detectado, "margen": args.margen, "t0_min": t0, "meseta_welch": float(meseta),
                    "piloto": args.piloto, "n_series_welch": int(series.shape[0]), "tol": args.tol, "ventana_welch": args.ventana_welch})

    # --- Número de réplicas ----------------------------------------------------
    print("[2/6] Número de réplicas ...")
    R0 = 10
    wq_piloto = []
    for flujos, t_fin in flujos_piloto[:R0]:
        filas = analizar_base(flujos, t0, t_fin)
        wq_piloto.append(np.mean([f["Wq"] for f in filas]))
    m0, h0 = ic95(wq_piloto)
    eps = 0.05 * m0
    R = int(math.ceil(R0 * (h0 / eps) ** 2))
    R_calc = R
    R = int(min(max(R, 30), 200)) if not args.rapido else 12
    resumen.update({"R0": R0, "Wq_piloto": float(m0), "h0_piloto": float(h0), "R_calculado": int(R_calc), "R": R})

    # --- Corrida final ---------------------------------------------------------
    print(f"[3/6] Corrida final: {R} réplicas ...")
    raices = np.random.SeedSequence([args.semilla, 1]).spawn(R)
    filas_caj_des, filas_caj_ant, filas_esc = [], [], []
    series_t = []
    t_fin_ref = None
    for r, ss in enumerate(raices):
        flujos, rng_ruteo, t_fin = generar_replica(ss, args.n_clientes)
        t_fin_ref = t_fin if t_fin_ref is None else min(t_fin_ref, t_fin)
        for d in analizar_base(flujos, t0, t_fin):
            d["replica"] = r; filas_caj_des.append(d)
        for d in analizar_base(flujos, 0.0, t_fin):
            d["replica"] = r; filas_caj_ant.append(d)
        for clave, d in analizar_escenarios(flujos, rng_ruteo, t0, t_fin).items():
            d["escenario"] = clave; d["replica"] = r; filas_esc.append(d)
        for f in flujos:
            series_t.append((f["llegada"], f["inicio"] - f["llegada"]))
    df_caj = pd.DataFrame(filas_caj_des)
    df_ant = pd.DataFrame(filas_caj_ant)
    df_esc = pd.DataFrame(filas_esc)
    df_caj.to_csv(os.path.join(res_dir, "cajeros_por_replica.csv"), index=False)
    df_esc.to_csv(os.path.join(res_dir, "escenarios_por_replica.csv"), index=False)

    # --- A: estadísticas por cajero -------------------------------------------
    print("[4/6] Puntos A y B ...")
    tabla_a = []
    for k in range(1, 4):
        sub = df_caj[df_caj.cajero == k]
        fila = {"cajero": k}
        for col in ["n", "S", "Wq", "W", "util", "Lq", "L"]:
            m, h = ic95(sub[col]); fila[col] = m; fila[col + "_h"] = h
        tabla_a.append(fila)
    tabla_a = pd.DataFrame(tabla_a)
    tabla_a.to_csv(os.path.join(res_dir, "A_estadisticas_por_cajero.csv"), index=False)
    anova = {}
    for col in ["S", "Wq", "W", "util"]:
        grupos = [df_caj[df_caj.cajero == k][col].values for k in range(1, 4)]
        F, p = stats.f_oneway(*grupos)
        anova[col] = {"F": float(F), "p": float(p)}
    resumen["anova"] = anova
    resumen["cajero_min_S"] = int(tabla_a.loc[tabla_a.S.idxmin(), "cajero"])
    resumen["cajero_max_S"] = int(tabla_a.loc[tabla_a.S.idxmax(), "cajero"])
    resumen["cajero_min_W"] = int(tabla_a.loc[tabla_a.W.idxmin(), "cajero"])
    resumen["cajero_max_W"] = int(tabla_a.loc[tabla_a.W.idxmax(), "cajero"])

    # --- B: promedio de usuarios por tipo -------------------------------------
    tabla_b = []
    for k in range(1, 4):
        sub = df_caj[df_caj.cajero == k]
        for t in range(4):
            m, h = ic95(sub[f"n_{t}"])
            tabla_b.append({"cajero": f"Cajero {k}", "tipo": TIPOS[t], "usuarios_por_replica": m, "h": h,
                            "usuarios_por_hora": float((sub[f"n_{t}"] / sub["span_h"]).mean())})
    tabla_b = pd.DataFrame(tabla_b)
    # promedio sobre la totalidad de cajeros (por cajero y por réplica)
    tot = []
    for t in range(4):
        v = df_caj[f"n_{t}"].values
        m, h = ic95(v)
        wq = df_caj[f"Wq_{t}"].mean(); w = df_caj[f"W_{t}"].mean()
        por_hora = float((df_caj[f"n_{t}"] / df_caj["span_h"]).mean())
        l_t = float((df_caj[f"n_{t}"] / (df_caj["span_h"] * 60) * df_caj[f"W_{t}"]).mean())
        tot.append({"tipo": TIPOS[t], "prom_por_cajero": m, "h": h,
                    "pct": 100 * v.mean() / df_caj["n"].mean(),
                    "total_3_cajeros": 3 * m, "por_hora_cajero": por_hora,
                    "por_hora_teorico": float(PROB[t] / E_A * 60),
                    "L_tipo_cajero": l_t, "L_tipo_total": 3 * l_t, "Wq": wq, "W": w})
    tabla_b_tot = pd.DataFrame(tot)
    tabla_b.to_csv(os.path.join(res_dir, "B_usuarios_por_tipo_y_cajero.csv"), index=False)
    tabla_b_tot.to_csv(os.path.join(res_dir, "B_usuarios_por_tipo_total.csv"), index=False)
    resumen["horas_ventana"] = float((t_fin_ref - t0) / 60)

    # --- C: escenarios --------------------------------------------------------
    print("[5/6] Punto C: escenarios ...")
    tabla_c = []
    for clave, (nombre, _, c) in ESCENARIOS.items():
        sub = df_esc[df_esc.escenario == clave]
        fila = {"escenario": clave, "descripcion": nombre, "cajeros": c}
        for col in ["Wq", "W", "p_wq10", "p_espera", "util", "util_max", "Lq"] + [f"Wq_{t}" for t in range(4)]:
            m, h = ic95(sub[col]); fila[col] = m; fila[col + "_h"] = h
        fila["cumple_Wq"] = bool(fila["Wq"] <= CRIT_WQ_MAX)
        fila["cumple_p10"] = bool(fila["p_wq10"] <= CRIT_P10_MAX)
        fila["cumple_util"] = bool(fila["util_max"] <= CRIT_UTIL_MAX)
        fila["cumple_todo"] = fila["cumple_Wq"] and fila["cumple_p10"] and fila["cumple_util"]
        tabla_c.append(fila)
    tabla_c = pd.DataFrame(tabla_c)
    tabla_c.to_csv(os.path.join(res_dir, "C_escenarios.csv"), index=False)

    # --- D: verificación, calibración, validación -----------------------------
    print("[6/6] Punto D y E ...")
    verif = verificar_codigo(args.semilla)
    cal = calibrar_generadores(args.semilla)
    lam_c = 1 / E_A; mu = 1 / E_S
    n_val, r_val, k_val = (8000, 60, 2000) if not args.rapido else (2000, 10, 500)
    val_mm1 = []
    for rho in [0.3, 0.5, 0.7, E_S / E_A, 0.85]:
        lam = rho * mu
        m, h = simular_mmc(args.semilla + int(rho * 1000), lam, mu, 1, n_val, r_val, k_val)
        val_mm1.append({"rho": rho, "wq_sim": m, "wq_h": h, "wq_teo": lam / (mu * (mu - lam))})
    val_mmc = []
    for c in (3, 4, 5):
        lam = 3 * lam_c
        m, h = simular_mmc(args.semilla + 77 + c, lam, mu, c, n_val, r_val, k_val)
        val_mmc.append({"c": c, "wq_sim": m, "wq_h": h, "wq_teo": erlang_c_wq(lam, mu, c)})
    pd.DataFrame(val_mm1).to_csv(os.path.join(res_dir, "D_validacion_mm1.csv"), index=False)
    pd.DataFrame(val_mmc).to_csv(os.path.join(res_dir, "D_validacion_mmc.csv"), index=False)
    resumen["verificacion"] = [{"prueba": n, "ok": o, "detalle": d} for n, o, d in verif]
    cal_json = {k: v for k, v in cal.items() if k != "serv_muestra"}
    resumen["calibracion"] = cal_json
    resumen["validacion_mm1"] = val_mm1
    resumen["validacion_mmc"] = val_mmc

    # --- E: antes y después ---------------------------------------------------
    cmp_ = {}
    for col in ["Wq", "W", "p_espera", "p_wq10", "util", "Lq"]:
        cmp_[col] = {"antes": float(df_ant[col].mean()), "despues": float(df_caj[col].mean())}
    resumen["antes_despues"] = cmp_
    dia = [esp[ll <= 720] for ll, esp in series_t]
    resumen["primer_dia_Wq"] = float(np.mean([d.mean() for d in dia]))   # 12 h de operación arrancando vacío

    # --- Gráficas --------------------------------------------------------------
    fig_cajeros(df_caj, os.path.join(fig_dir, "fig2_cajeros.png"))
    fig_tipos(df_caj, os.path.join(fig_dir, "fig3_tipos.png"))
    fig_escenarios(df_esc, os.path.join(fig_dir, "fig4_escenarios.png"))
    fig_proceso(os.path.join(fig_dir, "fig5_proceso_verificacion.png"))
    fig_validacion(cal, val_mm1, val_mmc, os.path.join(fig_dir, "fig6_calibracion_validacion.png"))
    fig_antes_despues(series_t, t0, t_fin_ref, df_ant, df_caj, os.path.join(fig_dir, "fig7_antes_despues.png"))

    # --- Guardar resumen -------------------------------------------------------
    def limpio(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        raise TypeError(type(o))
    with open(os.path.join(res_dir, "resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False, default=limpio)
    tabla_a.to_json(os.path.join(res_dir, "A.json"), orient="records", force_ascii=False)
    tabla_b_tot.to_json(os.path.join(res_dir, "B_total.json"), orient="records", force_ascii=False)
    tabla_c.to_json(os.path.join(res_dir, "C.json"), orient="records", force_ascii=False)

    # --- Resumen en consola ----------------------------------------------------
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"\nE[S]={E_S:.3f} min  E[A]={E_A:.3f} min  rho teórico={E_S/E_A:.4f}")
    print(f"Calentamiento detectado={k0_detectado}, con margen k0={k0} usuarios (T0={t0:.0f} min), meseta Welch={meseta:.2f} min, R={R}")
    print("\nA. Por cajero:\n", tabla_a[["cajero", "n", "S", "Wq", "W", "util"]].round(3))
    print("\nANOVA:", {k: round(v['p'], 3) for k, v in anova.items()})
    print("\nB. Por tipo (promedio por cajero y réplica):\n", tabla_b_tot.round(3))
    print("\nC. Escenarios:\n", tabla_c[["escenario", "Wq", "Wq_h", "p_wq10", "util", "util_max", "cumple_todo"]].round(3))
    print("\nVerificación:", [(n, o) for n, o, _ in verif])
    print("Calibración:", cal_json)
    print("Validación M/M/1:", [(round(v['rho'], 3), round(v['wq_sim'], 2), round(v['wq_teo'], 2)) for v in val_mm1])
    print("Validación M/M/c:", [(v['c'], round(v['wq_sim'], 2), round(v['wq_teo'], 2)) for v in val_mmc])
    print("Antes/después:", {k: {a: round(b, 3) for a, b in v.items()} for k, v in cmp_.items()})


if __name__ == "__main__":
    main()
