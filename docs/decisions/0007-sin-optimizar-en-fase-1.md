# 0007 — No optimizar el árbol en la fase 1

- **Estado:** Aceptada.
- **Spec:** `.claude/specs/01-cart-tree.md` §8

## Contexto

En el M1 y el M2 se postergaron varias optimizaciones hasta el M5: la matriz one-hot se rearma por atributo, el nodo calcula dos veces los conteos y el Gini (builder y splitter) y no se preordena `X`. §8 dice que se optimiza solo si no se alcanzan los objetivos, y antes hay que perfilar.

Medición del 2026-12-01 (`benchmarks/bench_fit.py`, commit `59f8e3c`): rango de 5 corridas, cada una con la mediana de 5 repeticiones, en una VM aarch64 compartida de 2 núcleos (Python 3.13, numpy 2.5, sklearn 1.8):

| Caso | Nuestro | sklearn | Objetivo |
|---|---|---|---|
| `fit` breast_cancer (569×30) | 0.07–0.17 s | 0.008–0.013 s | < 0.2 s |
| `fit` `make_classification(10_000, 20)` | 1.6–2.4 s | 0.25–0.57 s | < 5 s |
| `predict` de 100 000 filas | 0.03–0.06 s | 0.009–0.016 s | < 0.5 s |

Los tres objetivos se cumplen en todas las corridas. El margen más chico es el de breast_cancer: en una corrida con la máquina cargada llegó a 0.17 s. El perfil del `fit` de 10 000×20 muestra que el 89 % del tiempo es `_feature_splits` (12 400 llamadas, una por nodo y atributo). Ese tiempo se reparte entre muchas operaciones chicas de numpy (`argsort`, `cumsum`, reducciones, `gini`), sin un cuello de botella único. Con `max_features="sqrt"`, como en un bosque, el mismo `fit` tarda 0.47 s.

## Decisión

No aplicar ninguna optimización en la fase 1. Las optimizaciones postergadas se reconsideran cuando se estime el presupuesto de cómputo de la fase 4 (pregunta 7 de `docs/open-questions.md`), con el bosque de la fase 3 ya escrito y medido.

## Por qué

- Se cumplen los objetivos y §8 pide no optimizar en ese caso.
- Cada optimización toca el splitter, que es lo que la fase 2 va a usar. Conviene que el splitter quede simple hasta que el selector ponderado esté verificado.
- El costo que importa es el del bosque: del orden de 0.5 s por árbol en 10 000×20, o sea ~50 s por bosque de 100 árboles. Si eso multiplicado por la grilla de α, semillas y particiones no entra en el presupuesto, recién ahí se sabe cuánto hay que ganar y si alcanza con numpy o hace falta numba.

## Alternativas descartadas

- **Aplicar ahora las optimizaciones postergadas:** riesgo de romper la equivalencia sin necesidad. Además, no se sabe si alcanzan para la fase 4.
- **numba ya:** agrega una dependencia y un segundo camino de código que habría que verificar contra sklearn otra vez.

## Consecuencias

- El benchmark queda como referencia. El test `tests/test_benchmarks.py` solo verifica que el script corre, porque los tiempos en los runners compartidos del CI no son confiables.
- Cualquier optimización futura tiene que dejar en verde `tests/test_equivalence_sklearn.py` sin cambiar los tests.
