# Estado del proyecto (para retomar)

Última actualización: 2026-12-14. Solo dice dónde estamos y qué sigue; el historial está en git, en `docs/project/chronicle.md` y en `docs/decisions/`. Actualizarlo cuando cambia el próximo paso, no en cada sesión.

## Dónde está cada cosa

| Documento | Para qué |
|---|---|
| `CLAUDE.md` | Qué es el proyecto, invariantes, convenciones. Leerlo siempre primero |
| `.claude/specs/00-roadmap.md` | Plan de las 4 fases, hitos, forma de trabajo, riesgos |
| `.claude/specs/NN-*.md` | Contrato de corrección de cada fase de software: interfaz, comportamiento exacto, tests, cuándo está terminada |
| `docs/decisions/` | Por qué se eligió cada cosa y qué se descartó |
| `docs/open-questions.md` | Preguntas de diseño abiertas (quedan la 6 y la 7, de la fase 4) |
| `docs/project/` | Investigación: brief, preguntas (congeladas), literatura, log y crónica (`chronicle.md`: el día a día y los pendientes) |
| `README.md` | Cara pública, en inglés, con "Known differences from scikit-learn" |

## Dónde estamos

- **Fase 1 terminada** (2026-12-01): árbol CART verificado contra sklearn en tres capas.
- **Investigación:** preguntas congeladas en v1.0 (Q1 principal, Q3 secundaria; Q2 descartada), literatura activa.
- **Fase 2 terminada** (2026-12-03): `GainWeightedSelector`, `DietterichSelector`, `MultinomialSelector` y diagnóstico por nodo, cada hito revisado con `/code-review`; piloto de calibración de T (E001); decisiones 0008–0014.

## Próximo paso

- **Datos congelados** (2026-12-03): 29 datasets de OpenML-CC18, 10 de desarrollo y 19 apartados (`docs/project/03-data.md`, `data/manifest.json`, decisión 0015).
- **Diseño experimental congelado** (2026-12-10, tag `design-v1.0`; `docs/project/04-design.md` v1.1 con el desvío DEV01, decisiones 0016, 0019–0023): reglas sin mínimos efectos, solo la dirección pre-registrada y el tamaño con IC; δ = 0.5 pp fijo; grilla de la familia desde los pilotos E002–E004; H3.1 (máximos locales) confirmatoria, con un control de top-p calibrado en E007 y revisado en E008. H1.1 elige la configuración por dataset con validación en el resto del pool (0023). Pilotos de desarrollo: E005 y E009 (Q1), E006–E008 (Q3). El dry run del análisis pasa.
- **Fase 3 terminada** (2026-12-03, CI en verde): `gwtree.RandomForestClassifier` con `tree_proba`; con T = 0 reproduce a RF de sklearn en distribución (`uv run pytest -m control`, ~20 min; decisiones 0017–0018).
- **Fase 4 empezada** (2026-12-04): runner del protocolo (`experiments/mechanism.py`), generadores sintéticos verificados contra los errores de Bayes de R20 (`experiments/synthetic.py`) y figuras (`analysis/plot_mechanism.py`).

1. Diseño congelado (v1.0, tag `design-v1.0`) y corrida confirmatoria hecha (E010–E012, `docs/project/log.md`): H1.1 inconclusive, H1.2 refuted, H3.1 refuted. La revisión (`docs/project/reviews/review-2026-12-14.md`) encontró un bug en cómo se juntan los dos mfeat; con el arreglo (DEV01, E013, exploratorio) H1.1 da supported y H3.1 inconclusive.
2. Discutir los hallazgos #2 y #3 de la revisión y escribir.

## Pendientes de ingeniería que no son de la fase actual

- Con el bosque de la fase 3 medido: presupuesto de cómputo (pregunta 7) y, según eso, las optimizaciones postergadas en `0007` (one-hot por atributo, conteos y Gini calculados dos veces, validación de pesos con `_check_sample_weight`, estructuras auxiliares del builder).

## Cómo retomar en otra computadora

```bash
git clone https://github.com/bravoivanagustin/gain-weighted-trees.git
cd gain-weighted-trees
uv sync               # instala Python 3.13 y las dependencias exactas de uv.lock
uv run pytest         # tiene que dar 4125 tests en verde (~1 min)
uv run ruff check . && uv run ruff format --check .
uv run python benchmarks/bench_fit.py   # tiempos contra sklearn (~1 min)
```

Requisitos: `git` y `uv` (≥ 0.10). uv descarga Python 3.13 si no está instalado.

La memoria de Claude Code es local de cada máquina y no viaja con el repo: el contexto necesario está en los documentos de la tabla. En una sesión nueva, alcanza con pedir "leé `.claude/STATUS.md` y seguimos".
