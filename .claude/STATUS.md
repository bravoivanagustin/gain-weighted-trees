# Estado del proyecto (para retomar)

Última actualización: 2026-12-03. Solo dice dónde estamos y qué sigue; el historial está en git, en `docs/project/chronicle.md` y en `docs/decisions/`. Actualizarlo cuando cambia el próximo paso, no en cada sesión.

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
- **Diseño experimental activo, sin congelar** (`docs/project/04-design.md`, decisión 0016). Pendiente de charlar con el usuario: sacar los mínimos efectos (10 % de varianza, Δρ = 0.02, cuenta de victorias) y dejar solo la dirección pre-registrada más estimaciones con IC; δ queda como regla de selección, calibrada con el piloto. El dry run del análisis pasa.

- **Fase 3 terminada** (2026-12-03, salvo ver el CI después del push): `gwtree.RandomForestClassifier` con `tree_proba`; con T = 0 reproduce a RF de sklearn en distribución (`uv run pytest -m control`, ~20 min; decisiones 0017–0018). Un bosque de 100 árboles con 1700×20 tarda ~8 s.
1. Runner de la fase 4 (protocolo de 0016) y generadores sintéticos; después el piloto en desarrollo, empezando por un par de datasets chicos.
2. Piloto completo en los datasets de desarrollo: ruido entre semillas y cobertura de las grillas. Con eso se ajustan los mínimos efectos y se congela el diseño (tag `design-v1.0`).
3. Corrida confirmatoria en los 19 apartados (~30 h con 2 núcleos).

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
