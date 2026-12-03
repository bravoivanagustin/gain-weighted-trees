# 00 — Hoja de ruta del proyecto

Este documento es el plan maestro. Cubre las 4 fases con distinto nivel de detalle: la fase 1 está especificada en `01-cart-tree.md`; las fases 2–4 tienen acá solo el objetivo, la condición de entrada y lo que falta decidir. Cada fase tiene su propia spec `NN-nombre.md` antes de empezar a implementarla.

## Fases

| Fase | Objetivo | Spec | Condición para empezar | Estado |
|---|---|---|---|---|
| 1 | Árbol CART propio en numpy, verificado contra sklearn | `01-cart-tree.md` | — | **Terminada** (2026-12-01): M0–M5 hechos y definición de terminado de §9 cumplida |
| 2 | `GainWeightedSelector` (temperatura, top-k, top-p) y selectores de comparación (Dietterich top-k, Multinomial RF en dos etapas) | `02-gain-weighted-selector.md` | Fase 1 terminada; `docs/project/01-questions.md` y `02-literature.md` activos; preguntas 1–5 de `docs/open-questions.md` resueltas | **Terminada** (2026-12-03): M1–M4 hechos y revisados, piloto E001, decisiones 0008–0014, CI en verde |
| 3 | Bosque propio: bootstrap como pesos + `max_features` + selector | `03-forest.md` | Fase 2 terminada; preguntas de investigación congeladas antes de mirar resultados de bosques | **Terminada salvo CI** (2026-12-03): M1–M3 hechos y revisados, controles contra sklearn en verde (`pytest -m control`), decisiones 0017–0018. Falta ver el CI en verde después del push |
| 4 | Experimentos: sesgo, varianza y `ρ` en función de α, contra RF, ExtraTrees y Dietterich top-k | `docs/project/04-design.md` (lo arma `experiment-design`; reemplaza a la spec 04) | Fase 3 terminada y control "α → ∞ reproduce RF" en verde; `03-data.md` con la separación desarrollo/evaluación congelada; preguntas 6–7 resueltas en el diseño | No empezada |

## Fase 1 en detalle

Los hitos y su criterio de "terminado" están en `01-cart-tree.md` §9. Esta tabla agrega el estado y las tareas.

| Hito | Estado | Tareas |
|---|---|---|
| M0 — repo, CI, esqueleto | Hecho (CI en verde en GitHub) | — |
| M1 — `_criterion`, `_splitter`, `_selector`, con pesos | Hecho (2026-11-28): 101 tests en verde, ruff limpio, `/code-review` hecho, CI en verde | 1. tests de `_criterion` (§7.1) → implementar; 2. test de fuerza bruta del splitter y casos borde (float32, repetidos, `min_samples_leaf`, pesos) → implementar `CandidateSplits` y el splitter; 3. tests de `BestSplitSelector` → implementar |
| M2 — builder, `fit`, `predict`, `predict_proba`, `apply` | Hecho (2026-11-28): 182 tests, cobertura 100 %, `/code-review` hecho | 1. tests del builder (§7.1), incluidas las propiedades con hypothesis; 2. `_tree.py` (arrays paralelos, §3) y el builder (§5.4); 3. validación de entrada y de `sample_weight` (§2); 4. tests de API (§7.3) → clasificador |
| M3 — corrección contra sklearn | Hecho (2026-11-28): capas 1–3 en verde, grilla completa (3462 tests de equivalencia, ~50 s), `/code-review` hecho | 1. capa 1; 2. helper de muestras por nodo + capa 2; 3. capa 3 |
| M4 — importancias, `export_text`, `get_depth`, `get_n_leaves` | Hecho (2026-11-28): importancias comparadas con sklearn en toda la grilla de la capa 1; `export_text` idéntico al de sklearn salvo dos diferencias documentadas en el README; `/code-review` hecho | — |
| M5 — benchmarks | Hecho (2026-12-01): los tres objetivos de §8 se cumplen, `/code-review` hecho, CI en verde. No se optimiza → `docs/decisions/0007` | `benchmarks/bench_fit.py`; si no se cumplen los objetivos de §8, perfilar antes de optimizar |

## Cómo se trabaja (confirmado el 2026-11-28)

1. **Tareas chicas.** Cada tarea es un commit y tiene un criterio de aceptación que se puede verificar: qué tests nombrados pasan y con qué comando.
2. **Tests primero**, sobre todo en M1–M3. Los tests contra sklearn se pueden escribir antes de la implementación porque el oráculo ya existe, y escribirlos obliga a fijar la interfaz de `CandidateSplits` y del builder.
3. **Un hito está terminado** cuando: sus tests están en verde, `ruff check` y `ruff format --check` pasan, el CI está en verde y la spec está actualizada si algo cambió.
4. **Commits directos en `main`**, sin ramas ni PRs por hito. El CI corre en cada push; si queda en rojo, se arregla en el commit siguiente, antes de seguir con otra tarea. Al cerrar cada hito se hace una pasada de `/code-review` sobre sus cambios, antes de marcarlo como terminado.
5. **Decisiones.** Cada decisión con alternativas descartadas va a `docs/decisions/` (una entrada por decisión).
6. **Este documento** se actualiza al cerrar cada hito, solo en la columna de estado; qué cambió y por qué va a la crónica y a las decisiones.
7. **Las specs son contratos de corrección, no diseño completo por adelantado.** Si un hito o un piloto muestra que algo de la spec no va, se corrige en el mismo commit que el código. Lo que no se cambia sin escribir una decisión nueva son las decisiones.

## Riesgos

| Riesgo | Mitigación |
|---|---|
| numpy puro es lento, porque el splitter devuelve **todos** los candidatos y no solo el mejor | Medir en M5 antes de optimizar; opciones en spec 01 §8 (evitar copias, preordenar, numba opcional). No sacrificar "todos los candidatos": es lo que habilita la fase 2 |
| La capa 2 tarda mucho en CI (un stump de sklearn por nodo, toda la grilla) | Marcar la grilla completa como test lento (`pytest -m slow`) y correr un subconjunto en cada push |
| Cambios internos de sklearn al subir de versión | Rango fijado en `>=1.8,<1.9` y procedimiento de actualización en `docs/decisions/0005-versiones-fijadas.md` |
| El control "α → ∞ reproduce RF" falla en la fase 4 | La fase 1 ya replica bootstrap como pesos y reglas de parada (0002, 0003). El desempate entre cortes empatados no es igual al límite del sorteo plano (pregunta 5 de `docs/open-questions.md`): definirlo en la spec 02 antes de interpretar una diferencia. Descartado eso, si falla, son bugs y no el método |
