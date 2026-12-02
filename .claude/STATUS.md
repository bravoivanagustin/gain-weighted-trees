# Estado del proyecto (para retomar)

Última actualización: 2026-12-02. Actualizar este archivo al terminar cada sesión de trabajo.

## Dónde está cada cosa

| Documento | Para qué |
|---|---|
| `CLAUDE.md` | Qué es el proyecto, invariantes, convenciones. Leerlo siempre primero |
| `.claude/specs/00-roadmap.md` | Plan maestro de las 4 fases, estado de cada hito, forma de trabajo, riesgos |
| `.claude/specs/01-cart-tree.md` | Spec de la fase 1 (terminada) |
| `.claude/specs/02-gain-weighted-selector.md` | Spec de la fase 2 (la actual): selectores aleatorios |
| `docs/decisions/` | Decisiones de diseño con sus alternativas descartadas (0001–0011) |
| `docs/open-questions.md` | Preguntas abiertas de las fases 2–4 |
| `README.md` | Cara pública, en inglés, con "Known differences from scikit-learn" |
| `docs/project/` | Documentos de investigación de la suite `research` (brief, preguntas, literatura, datos, diseño, log, crónica). Excepciones locales en `CLAUDE.md` |

## Resuelto

- **Verificación contra sklearn en capas** (igualdad exacta con `d = 1`, oráculo nodo por nodo con stumps, distribución con `max_features < d`) y no copiar el desempate entre atributos → `docs/decisions/0001`.
- **`sample_weight` entero** desde la fase 1 y bootstrap como pesos → `0002`.
- **Aritmética igual a sklearn 1.8**, verificada en su código: float32 en `FEATURE_THRESHOLD`, clave del argmin, fórmula de la mejora, reglas de parada → `0003`.
- **`NaN` → `ValueError`** (diferencia deliberada); `max_depth=0` → `ValueError` (igual que sklearn) → `0004`.
- **Versiones:** Python 3.13 (soporte desde 3.12), sklearn `>=1.8,<1.9` → `0005`.
- **Specs** en `.claude/specs/NN-nombre.md`.
- **Spec de la fase 1 revisada y lista para implementar.**
- **Esqueleto del repo (M0):** `pyproject.toml`, `uv.lock`, LICENSE MIT, `CITATION.cff`, README, `.gitignore`, `.gitattributes`, CI (lint + tests en 3.12/3.13), test de humo. **M0 cerrado:** CI en verde en GitHub (repo privado https://github.com/bravoivanagustin/gain-weighted-trees).
- **Forma de trabajo confirmada (2026-11-28)** → `00-roadmap.md`, "Cómo se trabaja": tareas chicas, tests primero, commits directos en `main` y `/code-review` al cerrar cada hito.
- **Revisión de los documentos (2026-11-27):**
  - Corregido: el desempate de la fase 1 **no** es el límite α → ∞ del sorteo plano (uniforme entre atributos empatados contra uniforme entre cortes empatados). Ahora es parte de la pregunta 5 de `docs/open-questions.md`.
  - Criterio de la capa 3 fijado: diferencia pareada dentro de 3 errores estándar → `0006`.
  - Rutas del `.venv` para Linux/macOS y Windows, raíz del repo en la spec y paso `max(mss, 2·msl)` en la spec §2.
  - CI: `actions/checkout@v5` y `astral-sh/setup-uv@v7` (Node 24). En verde y sin el aviso de Node 20.

- **M1 cerrado (2026-11-28), CI en verde:** `_criterion.py` (Gini idéntico bit a bit al de sklearn), `_splitter.py` (`CandidateSplits` con todos los cortes, `max_features` y atributos constantes como en `node_split_best`) y `_selector.py` (`SplitSelector`, `BestSplitSelector`). Tests contra fuerza bruta y contra stumps de sklearn con `d = 1`. Cobertura 99–100 %.
  - Del `/code-review` quedaron **sin aplicar a propósito**: (a) el splitter no valida que `idx` no esté vacío ni que los pesos sean enteros y positivos: le toca al builder y a `fit` en el M2, que tienen que garantizarlo y testearlo; (b) la matriz one-hot se rearma por atributo: optimización para el M5, no antes del M3.
- **M2 cerrado (2026-11-28):** `_tree.py` (arrays como `sklearn.tree._tree.Tree`, builder depth-first con las reglas de parada de sklearn, `apply` por niveles) y `classifier.py` (`DecisionTreeClassifier` con API de sklearn, validación de hiperparámetros con sus `_parameter_constraints` y de `sample_weight` entero). Prueba informal contra sklearn con `d = 1` sobre la grilla de §7.2: 3888/3888 árboles idénticos (no reemplaza a los tests del M3).
  - **Bug que encontró el `/code-review`:** el builder comparaba contra el umbral como `float` de Python; con NumPy 2 eso compara en float32 y, entre dos float32 vecinos con mantisa impar, el punto medio redondea al valor de la derecha: hijo vacío y `fit` colgado. Ahora el umbral queda en `np.float64`, el builder verifica que la partición coincida con `n_left` del splitter y hay tests de regresión (incluido uno con hypothesis que compara la partición del entrenamiento con `apply`).
  - **Decidido:** un `random_state` de tipo `Generator` se usa tal cual y cada `fit` lo avanza, como un `RandomState` en sklearn (con un int, cada fit es bit-idéntico). Los selectores tienen que ser sin estado. Documentado en el docstring.
  - **Sin aplicar a propósito (para el M5):** el nodo calcula dos veces los conteos y el Gini (builder y splitter); reemplazar la validación de pesos por `_check_sample_weight` de sklearn; simplificar las estructuras auxiliares del builder.
- **M3 cerrado (2026-11-28):** `tests/test_equivalence_sklearn.py` con las tres capas de §7.2 y la grilla completa; corre entero por defecto (~1 min en total); `-m "not slow"` deja un subconjunto que cubre todos los valores de cada hiperparámetro. Verificado con mutaciones: romper la poda por `min_impurity_decrease`, elegir el peor corte, desempatar al umbral mayor o calcular `value` sin pesos hace fallar tests (la capa 2 sola detecta las de poda y `value`).
  - Del `/code-review` quedaron sin aplicar: (a) la resolución de `min_samples_*` está duplicada en el test, pero un error ahí lo detecta la capa 1, que usa fracciones y pesos con ceros contra sklearn directamente; (b) el test de accuracy de train en árboles completos es débil (casi siempre da 1.0), pero lo pide la spec; (c) el helper que recorre el árbol en el test se deja independiente de `apply` a propósito.
- **M4 cerrado (2026-11-28):** `feature_importances_` (`Tree.compute_feature_importances(normalize=True)`, misma firma que sklearn; `Tree` guarda `n_features`) y `export_text` en `export.py`. Diferencias de `export_text` con sklearn, documentadas en el README: imprime el árbol entero (sklearn trunca debajo de la profundidad 10) y con una sola clase imprime la etiqueta (sklearn imprime el índice 0).
- **M5 cerrado (2026-12-01), fase 1 terminada:** `benchmarks/bench_fit.py` (mediana de 5 corridas contra sklearn; `--quick` para el test de humo, sin objetivos). Los tres objetivos de §8 se cumplen: `fit` de breast_cancer 0.07–0.17 s (el margen más chico), `fit` de 10 000×20 1.6–2.4 s, `predict` de 100 000 filas 0.03–0.06 s; de 3 a 14 veces más lento que sklearn. El 89 % del `fit` está en `_feature_splits`, repartido en muchas operaciones chicas de numpy. **No se optimiza** → `0007`: las optimizaciones postergadas del M1–M2 se reconsideran con el bosque medido y el presupuesto de la pregunta 7 (referencia: ~0.5 s por árbol con `max_features="sqrt"` en 10 000×20, ~50 s por bosque de 100 árboles). README con ejemplo de uso y tablas de equivalencia y benchmark.
  - Del `/code-review` se aplicaron todos los hallazgos (todos sobre el benchmark): objetivo de `predict` atado al tamaño de §8 (`--quick` no evalúa objetivos), test de humo rápido y que verifica los números, corrida de calentamiento, ratio sin división por cero, `-OO`, tipos `Callable`, y rangos con fecha y commit en el README. El test de humo además era intermitente (`predict` de 1000 filas se imprimía como `0.000`): ahora usa 4 decimales.
- **Suite de investigación adoptada (2026-12-02):** plugins `research` y `repo` (workbench). `docs/project/` con `CONVENTIONS.md` (copia sin cambios), brief v0.1 activo y log. Decidido: Conventional Commits desde ahora, crónica con `project-chronicle`, decisiones siguen en `docs/decisions/`, commits directos en `main`; la spec 04 se reemplaza por `docs/project/04-design.md`; resultados en `runs/` + `log.md`. `.gitignore` versiona `data/manifest.json` y `runs/*/meta.json`.
- **Framing y diseño de la fase 2 (2026-12-02):** preguntas de investigación congeladas (v1.0; Q2 descartada, Multinomial RF como comparación), literatura activa. Preguntas abiertas 1–5 resueltas → `0008` (softmax sobre `g/g_max`; secundaria con la fracción de peso del nodo), `0009` (sorteo plano, diagnóstico por nodo, corrección por umbrales como último recurso), `0010` (ganancia 0), `0011` (T = 0 es `BestSplitSelector`, tolerancia 1e-12). Spec `02-gain-weighted-selector.md` escrita.
- **Menor:** `pyproject.toml` pide `uv_build>=0.10,<0.11` y uv avisa con versiones más nuevas (0.13 acá). Funciona; revisarlo cuando convenga.

## Pendiente, en orden

1. **Fase 2:** revisar la spec `02-gain-weighted-selector.md` (el usuario) y arrancar el M1 (`weight_fraction` + `GainWeightedSelector`).
2. **Con el bosque de la fase 3 medido:** estimar el presupuesto de cómputo de la fase 4 (pregunta 7) y, según eso, retomar las optimizaciones de `0007`.

## Cómo retomar en otra computadora

```bash
git clone https://github.com/bravoivanagustin/gain-weighted-trees.git
cd gain-weighted-trees
uv sync               # instala Python 3.13 y las dependencias exactas de uv.lock
uv run pytest         # tiene que dar 3671 tests en verde (~1 min)
uv run ruff check . && uv run ruff format --check .
uv run python benchmarks/bench_fit.py   # tiempos contra sklearn (~1 min)
```

Requisitos: `git` y `uv` (≥ 0.10). uv descarga Python 3.13 si no está instalado.

La memoria de Claude Code es local de cada máquina y no viaja con el repo: todo el contexto necesario está en los documentos de la tabla de arriba. En una sesión nueva, alcanza con pedir "leé `.claude/STATUS.md` y seguimos".
