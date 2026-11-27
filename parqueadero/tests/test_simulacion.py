"""Pruebas de verificación del modelo. Ejecutar con:  python -m pytest -q"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import simulacion_parqueadero as sp


def test_ejemplo_manual():
    ini, sal = sp.cola_fifo(np.array([0., 1., 2.]), np.array([3., 3., 3.]))
    assert np.allclose(ini, [0, 3, 6]) and np.allclose(sal, [3, 6, 9])


def test_invariantes_fifo():
    tipos, ll, sv = sp.generar_flujo(np.random.default_rng(1), 5000)
    ini, sal = sp.cola_fifo(ll, sv)
    assert np.all(ini >= ll - 1e-12) and np.all(np.diff(sal) > 0)
    assert np.allclose(sal - ini, sv)


def test_motor_eventos_igual_recursion():
    _, ll, sv = sp.generar_flujo(np.random.default_rng(2), 3000)
    assert np.allclose(sp.cola_fifo(ll, sv)[1], sp.simular_eventos(ll, sv, 1)[1])
    assert np.allclose(sp.cola_multiservidor(ll, sv, 3)[1], sp.simular_eventos(ll, sv, 3)[1])


def test_parametros_teoricos():
    assert abs(sp.E_S - 3.6) < 1e-12 and abs(sp.E_A - 4.65) < 1e-12
    assert abs(sp.PROB.sum() - 1) < 1e-12


def test_validacion_mm1():
    mu = 1 / sp.E_S; lam = 0.5 * mu
    m, h = sp.simular_mmc(7, lam, mu, 1, 8000, 40, 2000)
    assert abs(m - lam / (mu * (mu - lam))) < 3 * h
