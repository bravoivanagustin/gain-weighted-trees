# 0014 — El costo del selector se mide sobre el mismo árbol, no comparando árboles distintos

- **Estado:** Aceptada (2026-12-03).
- **Spec:** `.claude/specs/02-gain-weighted-selector.md` §7

## Contexto

La spec 02 §7 pedía que `fit` con `GainWeightedSelector(temperature=1, top_p=0.9)` en `make_classification(10_000, 20)` tardara menos de 1.5× que con `BestSplitSelector`. Dio ≈ 5×. El perfil mostró que no es el selector:

- con T = 1 y `scale="max"` el sorteo es casi uniforme y el árbol crece a 4490 nodos internos contra 620 del voraz (con `random_state=0`);
- `select` es el 0.4 % del `fit` con `BestSplitSelector` y el 5–8 % con los selectores aleatorios (~120–200 µs por llamada contra ~2 ms del splitter por nodo).

El objetivo original comparaba árboles de distinto tamaño, así que medía cuánto crece el árbol y no cuánto cuesta sortear.

## Decisión

El objetivo pasa a ser: sobre el **mismo** árbol, `fit / (fit − tiempo en select) < 1.5`, es decir, el `fit` no tarda más de 1.5× lo que tardaría con un selector gratis (equivale a que `select` sea menos de un tercio del `fit`). Se mide con `GainWeightedSelector(temperature=1, top_p=0.9)` en `make_classification(10_000, 20)`, tomando la peor de tres semillas. `bench_fit.py` lo reporta también para Dietterich y Multinomial, sin objetivo.

## Por qué

- Aísla lo que la spec quería acotar ("el costo del selector es chico frente al splitter") y puede fallar: un selector varias veces más lento por llamada lo haría fallar.
- No depende de cuánto crece el árbol con cada selector ni de la semilla que define ese tamaño.
- El tamaño de los árboles es un resultado del método (más nodos con T alta) y se mide en la fase 4, no se penaliza como costo de implementación.

## Alternativas descartadas

- **Dejar el objetivo original y declararlo incumplido:** penaliza el tamaño del árbol, que no es costo del selector.
- **Tiempo de `fit` por nodo interno** (primera versión del M4, señalada en `/code-review`): los selectores aleatorios hacen muchos nodos chicos, baratos de cortar, así que la razón queda debajo de 1 aunque el sorteo sea caro; el objetivo no podía fallar.
- **Normalizar por la suma de `weighted_n_node_samples` de los nodos internos:** mejor que por nodo, pero el costo del splitter no es lineal en las filas (ordena) y sigue mezclando árbol y selector.
