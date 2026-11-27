# Actividad didáctica 2-M4 – Solución de un problema de parqueaderos

Simulación de los cajeros de pago del parqueadero del centro comercial **Supercentro**.
Cada cajero se modela como una cola **M/M/1** (FIFO, sin cambio de fila ni deserción) con
cuatro tipos de usuario (rápido, normal, lento y muy lento).

## Qué calcula el programa

| Punto del enunciado | Salida |
|---|---|
| Estado estable y número de réplicas | `figures/fig1_welch.png`, `results/resumen.json` |
| A. Cajero con menor y mayor tiempo de atención | `results/A_estadisticas_por_cajero.csv`, `figures/fig2_cajeros.png` |
| B. Promedio de usuarios de cada tipo | `results/B_usuarios_por_tipo_*.csv`, `figures/fig3_tipos.png` |
| C. Estrategia de mejora (¿bastan 3 cajeros?) | `results/C_escenarios.csv`, `figures/fig4_escenarios.png` |
| D. Verificación, calibración y validación | `results/D_validacion_*.csv`, `figures/fig5_*.png`, `figures/fig6_*.png` |
| E. Eliminación del transitorio (antes / después) | `figures/fig7_antes_despues.png` |

## Cómo ejecutarlo

```bash
python -m venv .venv && source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python simulacion_parqueadero.py            # corrida completa (≈ 1 min)
python simulacion_parqueadero.py --rapido   # corrida corta de prueba
python -m pytest -q tests                   # pruebas de verificación
```

Parámetros útiles: `--semilla` (por defecto 20261125), `--n_clientes`, `--piloto`,
`--ventana_welch`, `--tol`, `--margen`, `--salida`.
La misma semilla produce siempre los mismos resultados.

## Supuestos del modelo

1. Tiempos en minutos; llegadas y servicios exponenciales según el tipo de usuario (tabla del enunciado).
2. El tipo del usuario fija la media de su tiempo entre llegadas y la de su servicio.
3. 25 % rápidos, 20 % normales; el 55 % restante se reparte **por igual** (27,5 % lentos, 27,5 % muy lentos).
   Para cambiarlo, edite `PROB` al inicio del script.
4. Cada cajero recibe su propio flujo (modelo M/M/1 por cajero). Los escenarios con más cajeros
   reparten la demanda total de la salida (suma de los tres flujos).
5. Criterios de decisión del punto C (editables arriba del script): espera media ≤ 5 min,
   P(espera > 10 min) ≤ 10 % y utilización por cajero ≤ 85 %.

## Estructura

```
simulacion_parqueadero.py   código completo (modelo, análisis y gráficas)
tests/test_simulacion.py    pruebas de verificación
requirements.txt
results/                    tablas CSV/JSON y consola.txt de la última corrida
figures/                    gráficas PNG usadas en el informe
```
