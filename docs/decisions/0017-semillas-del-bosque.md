# 0017 — Semillas del bosque: un generador hijo por árbol, con el bootstrap primero

- **Estado:** Aceptada (2026-12-03)
- **Spec:** `.claude/specs/03-forest.md` §3

## Contexto

El invariante de reproducibilidad (`CLAUDE.md`) pide que toda la aleatoriedad salga de un único `np.random.Generator` creado en `fit` a partir de `random_state`. En el bosque hay dos fuentes por árbol: el bootstrap y los sorteos de cada nodo (permutación de atributos y selector).

El diseño ([0016](0016-protocolo-de-medicion-y-rho.md), `04-design.md`) usa la misma semilla de bosque para todos los métodos con el mismo conjunto de entrenamiento, para que las diferencias entre métodos sean pareadas. Eso solo sirve si la misma semilla da **el mismo bootstrap** en todos los métodos.

Si todos los árboles comparten un solo generador en secuencia, el árbol t recibe el estado que dejó el árbol t − 1. Ese estado depende de cuántos números consumió el selector, y eso cambia con T, `max_features` y el dataset. Entonces, desde el segundo árbol, dos métodos con la misma semilla tendrían bootstraps distintos.

## Decisión

- `fit` crea `rng = np.random.default_rng(random_state)` y le saca un generador hijo por árbol con `rng.spawn(n_estimators)`.
- Cada árbol usa su hijo primero para el bootstrap (`integers(0, n, n)` → `bincount`) y después lo pasa como `random_state` al árbol.

## Consecuencias

- **Bootstrap común:** con la misma semilla, el árbol t tiene el mismo bootstrap en todos los métodos y configuraciones. Las diferencias entre métodos sobre un mismo L_k quedan pareadas también árbol por árbol.
- **Prefijos estables:** el árbol t no depende de `n_estimators` (los hijos de `spawn` son `SeedSequence(…, spawn_key=(t,))`). Un bosque de 100 árboles contiene a los primeros 50 del de 500, cosa que sirve para el análisis de sensibilidad con M = 500.
- **Árboles independientes:** cada árbol se puede entrenar por separado y en cualquier orden con el mismo resultado. Más adelante se podría paralelizar por árbol sin cambiar resultados.
- No se reproducen los números de sklearn (que usa `RandomState.randint(MAX_INT)` por árbol). Igual que en la fase 1, el control contra `RandomForestClassifier` es en distribución.

## Alternativas descartadas

- **Un solo generador en secuencia para todo el bosque:** rompe el bootstrap común entre métodos (ver el contexto).
- **Semillas enteras sacadas del generador del bosque (`rng.integers(2**63, size=M)`), como sklearn:** también da bootstrap común y prefijos estables, pero las semillas sorteadas pueden repetirse y no hay garantía de independencia entre los streams. `spawn` es el mecanismo de numpy para esto.
- **Dos hijos por árbol, uno para el bootstrap y otro para el árbol:** separa más las fuentes, pero no agrega nada, porque el bootstrap se saca siempre primero y con un consumo fijo (n enteros).
