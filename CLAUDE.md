# CLAUDE.md

## Qué es este proyecto

Investigación sobre **cómo reducir la varianza de Random Forest** cambiando la manera en que cada árbol elige sus cortes.

- **Hipótesis.** CART elige siempre el corte de mayor ganancia. RF agrega azar con `max_features`, pero eso sortea por *ranking* y no tiene en cuenta *cuánto* mejor es un corte que otro. Proponemos **sortear el corte con probabilidad ponderada por su ganancia**. La familia elegida ([0008](docs/decisions/0008-softmax-normalizado-por-el-maximo.md)) es un softmax sobre la ganancia normalizada por la mejor del nodo, con temperatura `T`, top-k y top-p: con T = 0 se recupera CART; con T → ∞ el sorteo es uniforme entre los cortes con ganancia positiva. (La idea original se escribía `p ∝ gain^α`; donde quede "α → ∞", leer "T → 0".)
- **Mecanismo esperado.** La varianza de un ensamble es aproximadamente `ρσ² + (1−ρ)σ²/B`. Sortear bien los cortes debería bajar la correlación entre árboles (`ρ`) sin subir demasiado el error de cada árbol. **Hay que medir las dos cosas**, no solo la accuracy final.
- **Trabajo relacionado contra el que hay que compararse:**
  - Random Forest (Breiman, 2001)
  - Extremely Randomized Trees (Geurts et al., 2006; `ExtraTreesClassifier` en sklearn)
  - "Random split selection" de Dietterich (2000): elegir uniformemente entre los 20 mejores cortes.
  - Multinomial Random Forest (Bai et al., 2022): softmax en dos etapas, primero el atributo y después el umbral.

## Fases

1. **[TERMINADA] Árbol CART propio en numpy**, verificado nodo por nodo contra `sklearn.tree.DecisionTreeClassifier`. La especificación completa está en `.claude/specs/01-cart-tree.md`: leerla antes de tocar código.
2. **[TERMINADA]** `GainWeightedSelector`: selección ponderada por ganancia (temperatura, top-k, top-p), más los selectores de comparación Dietterich top-k y Multinomial RF (dos etapas: primero el atributo, después el umbral).
3. **[TERMINADA]** Bosque propio: bootstrap + `max_features` + selector.
4. **[EN CURSO]** Experimentos: sesgo, varianza y `ρ` en función de α, contra RF, ExtraTrees y Dietterich top-k. El plan es `docs/project/04-design.md` (no hay spec `04-…`).

No adelantar fases. Una fase empieza cuando la anterior tiene todos sus tests en verde.

Las specs viven en `.claude/specs/`, una por fase de software (1–3), con el formato `NN-nombre.md`, donde `NN` es el número de fase (por ejemplo, `02-gain-weighted-selector.md`). `00-roadmap.md` es el plan maestro.

Antes de la fase 2 van el framing de las preguntas de investigación y la búsqueda bibliográfica (`docs/project/01-questions.md` y `02-literature.md`). Las preguntas se congelan antes de que la fase 3 entrene el primer bosque cuyos resultados se miren: los controles de corrección (equivalencia con sklearn, "α → ∞ reproduce RF") no cuentan como mirar resultados.

## Contexto y estado

- **`.claude/STATUS.md`**: dónde estamos, el próximo paso y cómo retomar. Leerlo al empezar una sesión; actualizarlo cuando cambia el próximo paso. El historial no va ahí: está en git, en la crónica y en las decisiones.
- **`docs/decisions/`**: decisiones de diseño con sus alternativas descartadas. Antes de cambiar algo que una decisión fija, leerla; si se cambia, escribir una decisión nueva que la reemplace.
- **`docs/open-questions.md`**: preguntas abiertas de diseño de las fases 2–4 (no son preguntas de investigación; esas van en `docs/project/01-questions.md`).

## Research project docs
This project is managed with docs/project/. Read docs/project/CONVENTIONS.md
and docs/project/00-brief.md before planning any research or analysis work.
Cite question/hypothesis/experiment IDs (Q, H, E) when discussing results.
Day-to-day notes and follow-ups live in docs/project/chronicle.md.

### Excepciones locales a `docs/project/CONVENTIONS.md`

`CONVENTIONS.md` es una copia sin cambios de la suite de investigación; estas reglas de este proyecto mandan sobre ella y sobre las reglas de git del plugin `repo`:

- **Decisiones:** un solo registro, `docs/decisions/NNNN-titulo.md` (0001, 0002, …). No se usa `docs/project/decisions/`. Una referencia `D007` de la suite equivale a `docs/decisions/0007-…`.
- **Git:** commits directos en `main`, sin ramas ni PRs (decisión del usuario, 2026-11-28). Los mensajes siguen Conventional Commits desde el 2026-12-02 (`feat(selector): …`, ≤ 50 caracteres, sin IDs de hitos ni de investigación).
- **Estado:** `.claude/STATUS.md` dice dónde estamos y qué sigue; `docs/project/chronicle.md` (skill `project-chronicle`) es la crónica del día a día y la lista de pendientes. Cada cosa se escribe en un solo lugar: el porqué en `docs/decisions/`, el qué en la spec, el día a día en la crónica. Orden de lectura al empezar una sesión: `STATUS.md` → `docs/project/00-brief.md` → la spec de la fase actual.
- **Resultados:** cada corrida se registra con `experiment-log` en `docs/project/log.md` y `runs/E###/` (solo `meta.json` va a git).
- **Controles de corrección del software** (tests de equivalencia, benchmarks) no son experimentos y no van al log.

## Comandos

```bash
uv sync                                   # instalar dependencias
uv run pytest                             # todos los tests salvo los controles largos (~1.5 min)
uv run pytest -m control                  # bosque con T = 0 contra RF de sklearn (~20 min); correrlo si cambian el árbol, los selectores o el bosque
uv run pytest tests/test_equivalence_sklearn.py -x   # equivalencia con sklearn
uv run ruff check . && uv run ruff format --check .
uv run python benchmarks/bench_fit.py     # tiempos contra sklearn
```

## Arquitectura (detalle en `.claude/specs/01-cart-tree.md` §3–§5)

```
classifier.fit → builder (pila, depth-first, preorden)
                   ├── splitter: TODOS los cortes candidatos del nodo → CandidateSplits
                   └── selector.select(candidates, rng) → índice | None
```

- **`src/gwtree/_splitter.py`**: devuelve **todos** los candidatos con su ganancia, no solo el mejor. Esto es lo que habilita la fase 2; no "optimizarlo" devolviendo solo el máximo.
- **`src/gwtree/_selector.py`**: el único lugar donde se decide qué corte usar. Las variantes nuevas implementan el protocolo `SplitSelector` sin tocar el builder ni el splitter.
- **`src/gwtree/_tree.py`**: arrays paralelos con las mismas convenciones que `sklearn.tree._tree.Tree`, para poder compararlos campo por campo.

## Invariantes (no romper)

- **Corrección contra sklearn (verificación en capas, spec §7.2).** Con `BestSplitSelector` y `max_features=None`:
  1. con un solo atributo, el árbol es **idéntico** al de sklearn campo por campo (estructura, umbrales, `value` e importancias);
  2. con cualquier dato, **cada nodo interno elige un corte de ganancia máxima y cada hoja se detiene por la misma regla que sklearn**, verificado nodo por nodo con stumps de sklearn;
  3. con `max_features < d`, la accuracy coincide **en distribución**.

  Los empates entre atributos se resuelven con nuestro propio RNG: cualquier corte empatado es CART válido y no se intenta copiar el desempate de sklearn. Si un cambio rompe `test_equivalence_sklearn.py`, el cambio está mal.
- **Fuente de verdad.** Ante una duda de semántica (umbrales, empates, criterios de parada), la referencia es el **código** de sklearn de la versión instalada (los `sklearn/tree/*.pyx` dentro del `site-packages` del `.venv`: `.venv/lib/python3.13/site-packages/sklearn/tree/` en Linux y macOS, `.venv/Lib/site-packages/sklearn/tree/` en Windows), no la documentación ni la memoria.
- **Reproducibilidad.** Toda la aleatoriedad sale de un único `np.random.Generator` creado en `fit` a partir de `random_state`. Prohibido usar `np.random.*` global o `random`. Con la misma semilla, el resultado tiene que ser bit-idéntico.
- **Sin pandas en `src/`.** Internamente `X` es un array `float32`, `y` son enteros `intp` y `sample_weight` es `float64` con valores enteros ≥ 0, como en sklearn.
- **Bootstrap como pesos.** El bosque pasa el bootstrap como `sample_weight = bincount(indices)`, igual que `RandomForestClassifier`, nunca como filas repetidas: las copias contarían para `min_samples_leaf` y romperían el control contra RF.
- **Sin bucles de Python por muestra.** Se vectoriza por atributo con numpy. Primero correcto, después rápido: no optimizar antes de que pase la equivalencia.

## Convenciones

- Python 3.12+ (desarrollo en 3.13, fijado en `.python-version`), uv, ruff (lint y formato), pytest + hypothesis.
- sklearn fijado en `>=1.8,<1.9` a propósito: copiamos semánticas internas que cambian entre versiones. No subirlo sin releer sus `.pyx` y volver a pasar la verificación contra sklearn.
- Los identificadores van en inglés y siguen los nombres de sklearn (`max_features`, `min_samples_leaf`, `tree_`, `classes_`).
- API compatible con sklearn: heredar de `BaseEstimator`/`ClassifierMixin` y que `__init__` solo guarde parámetros.
- Cada diferencia conocida con sklearn se documenta en el README ("Known differences from scikit-learn"), con su causa.

## Reglas para los experimentos (fases 3–4)

- Comparar siempre con los mismos `n_estimators`, `max_features`, datos y particiones para todos los métodos.
- Usar validación cruzada repetida con varias semillas y reportar media ± desvío. **Nunca elegir semillas ni hiperparámetros mirando el test.**
- Medir el mecanismo, no solo el accuracy: error medio de cada árbol, correlación promedio entre árboles y varianza de las predicciones entre bosques entrenados con distintas semillas.
- Cada corrida se registra con `experiment-log` (`docs/project/log.md` y `runs/E###/meta.json`, con la config, las semillas y el commit), para poder regenerar cada número y cada gráfico.
- Antes de afirmar que el método reduce la varianza, controlar que tu bosque con α → ∞ reproduzca a `RandomForestClassifier` en distribución. Si no lo reproduce, las diferencias pueden ser bugs y no el método.
