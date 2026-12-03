# Estado del proyecto (para retomar)

Última actualización: 2026-12-02. Solo dice dónde estamos y qué sigue; el historial está en git, en `docs/project/chronicle.md` y en `docs/decisions/`. Actualizarlo cuando cambia el próximo paso, no en cada sesión.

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
- **Fase 2 en curso:** M1 hecho (`GainWeightedSelector`, `weight_fraction`, filtro por `min_impurity_decrease` → `0012`), revisado con `/code-review`. Piloto de calibración de T hecho (E001 en `docs/project/log.md`; la grilla de T se fija en experiment-design). M2 hecho (`DietterichSelector`, `MultinomialSelector`, fidelidad a los originales → `0013`), revisado con `/code-review`.

M3 hecho (diagnóstico por nodo `n_candidates` y `n_feature_candidates`, contados antes del filtro de `0012`), revisado con `/code-review`.

M4 hecho (benchmark con el costo del selector medido sobre el mismo árbol → `0014`; README con los selectores), revisado con `/code-review`.

## Próximo paso

1. Cerrar la fase 2 cuando el CI esté en verde: roadmap y `CLAUDE.md`.
2. Antes de la fase 3: data-audit (datasets con criterio fijo) y conseguir R7; después la spec 03 (bosque).

Los pendientes de investigación (conseguir R7, data-audit antes de la fase 3) están en los follow-ups de la crónica: `python3 ~/.claude/plugins/cache/workbench/research/1.0.0/skills/project-chronicle/scripts/chronicle.py followups`.

## Pendientes de ingeniería que no son de la fase actual

- Con el bosque de la fase 3 medido: presupuesto de cómputo (pregunta 7) y, según eso, las optimizaciones postergadas en `0007` (one-hot por atributo, conteos y Gini calculados dos veces, validación de pesos con `_check_sample_weight`, estructuras auxiliares del builder).
- `pyproject.toml` pide `uv_build>=0.10,<0.11` y uv avisa con versiones más nuevas. Funciona; revisarlo cuando convenga.

## Cómo retomar en otra computadora

```bash
git clone https://github.com/bravoivanagustin/gain-weighted-trees.git
cd gain-weighted-trees
uv sync               # instala Python 3.13 y las dependencias exactas de uv.lock
uv run pytest         # tiene que dar 3853 tests en verde (~1 min)
uv run ruff check . && uv run ruff format --check .
uv run python benchmarks/bench_fit.py   # tiempos contra sklearn (~1 min)
```

Requisitos: `git` y `uv` (≥ 0.10). uv descarga Python 3.13 si no está instalado.

La memoria de Claude Code es local de cada máquina y no viaja con el repo: el contexto necesario está en los documentos de la tabla. En una sesión nueva, alcanza con pedir "leé `.claude/STATUS.md` y seguimos".
