# SPEC — Selectores aleatorios de cortes (fase 2)

## 0. Contexto y objetivo

La fase 1 dejó un árbol CART verificado contra sklearn con la elección del corte desacoplada en `SplitSelector` (spec 01, §4). Esta fase agrega los selectores que la fase 4 necesita para responder Q1 (`docs/project/01-questions.md` v1.0, congelado):

1. **`GainWeightedSelector`**: la familia del proyecto, softmax sobre la ganancia con temperatura, top-k y top-p.
2. **`DietterichSelector`**: uniforme entre los k mejores cortes (R3 en `docs/project/02-literature.md`).
3. **`MultinomialSelector`**: el sorteo en dos etapas de Multinomial RF (R4, R6).

Las decisiones que fijan el diseño son [0008](../../docs/decisions/0008-softmax-normalizado-por-el-maximo.md) (familia y normalización), [0009](../../docs/decisions/0009-sorteo-plano-sin-corregir-umbrales.md) (sorteo plano y diagnóstico), [0010](../../docs/decisions/0010-cortes-con-ganancia-cero.md) (ganancia 0), [0011](../../docs/decisions/0011-temperatura-cero-y-tolerancia.md) (T = 0 y tolerancia) y [0013](../../docs/decisions/0013-fidelidad-de-dietterich-y-multinomial-rf.md) (fidelidad de los métodos de comparación). Esta spec dice **qué** hace el código; las decisiones dicen por qué no se hizo otra cosa.

### No-objetivos (fase 2)
- **Bosque, bootstrap y métricas** (`ρ`, fuerza, varianza): fase 3 y 4.
- **ExtraTrees** no es un selector: sortea umbrales en vez de elegir entre los candidatos, así que necesitaría otro splitter. En la fase 4 se usa `sklearn.ensemble.ExtraTreesClassifier`; si hace falta en nuestro bosque, se decide en la spec 03.
- **Lo que Multinomial RF hace fuera del selector** (sin bootstrap, mitad de los datos para la estructura y mitad para las hojas, sin `max_features`): se compara en las mismas condiciones que los demás (Q1). Reproducir la configuración original se decide en el diseño de la fase 4.
- **Variantes no declaradas:** normalización por la impureza del padre (exploratoria, 0008), corrección por cantidad de umbrales (último recurso, 0009), máximos locales (Q3, solo si Q1 sale mal), min-p. No se implementan en esta fase.
- **Optimizar el splitter** (decisión 0007).

---

## 1. Archivos

```
src/gwtree/
├── _selector.py      # + GainWeightedSelector, DietterichSelector, MultinomialSelector
├── _splitter.py      # + CandidateSplits.weight_fraction y take (§3)
├── _tree.py          # + filtro por min_impurity_decrease (§3) y diagnóstico por nodo (§5)
├── classifier.py     # fit llama a selector.validate() si existe (§2)
└── __init__.py       # exporta los tres selectores y BestSplitSelector
tests/
├── candidates.py                    # make_candidates compartido
├── test_selector.py                 # BestSplitSelector
├── test_gain_weighted_selector.py   # §6.1 de GainWeightedSelector (uno por selector)
├── test_dietterich_selector.py      # §6.1 de DietterichSelector
├── test_multinomial_selector.py     # §6.1 de MultinomialSelector
├── test_selector_sampling.py        # §6.2 (frecuencias empíricas)
└── test_tree_builder.py             # + §6.3
```

`docs/open-questions.md`: preguntas 1–5 ya resueltas. README: los selectores van al ejemplo de uso y "Known differences" no cambia (ningún selector nuevo es CART).

---

## 2. Reglas comunes a los tres selectores

Cada selector implementa el protocolo de la spec 01 (§4.2) y además expone:

```python
def probabilities(self, candidates: CandidateSplits) -> np.ndarray:
    """float64 (m,): probabilidad de elegir cada candidato; suma 1 si m > 0."""
```

`select` **tiene que** muestrear de esa distribución, así los tests verifican la distribución sin depender del RNG (§6.1) y verifican aparte que `select` la respeta (§6.2).

- **`m == 0`** → `select` devuelve `None` (hoja), como `BestSplitSelector`.
- **Ganancia 0** (0010, 0011): un candidato con `gain <= ZERO_GAIN = 1e-12` es nulo.
  - Si **todos** son nulos → se elige como `BestSplitSelector` (`probabilities` es one-hot en ese índice) y **no se consume el RNG**.
  - Si hay alguno positivo → los nulos tienen probabilidad 0. (Excepción: `MultinomialSelector`, §4.3.)
- **Límite voraz exacto** (0011): con T = 0 (`GainWeightedSelector`) o `k = 1` (`DietterichSelector`), el selector delega en `BestSplitSelector` y no consume el RNG. Con la misma semilla, el árbol es **bit a bit** el de la fase 1.
- **Consumo del RNG:** cuando sortea, cada `select` hace exactamente **una** llamada `rng.random()` e invierte la distribución acumulada en orden canónico (`np.searchsorted(np.cumsum(p), u, side="right")`, acotado al último candidato con `p > 0`, porque la suma acumulada puede terminar apenas debajo de 1). `MultinomialSelector` hace dos (atributo y umbral). Nada de `rng.choice` con distinto consumo según `m`: así la reproducibilidad no depende de detalles de numpy.
- **Orden canónico** (spec 01, §4.1): atributos en el orden sorteado, umbrales ascendentes; cada atributo es un bloque contiguo. Todo ranking (top-k, top-p, el top-k de Dietterich) ordena por `weighted_child_impurity` ascendente con `kind="stable"` sobre el orden canónico: es la clave de `BestSplitSelector` y da el mismo orden que la ganancia descendente, pero dos cortes empatados pueden redondear distinto en `gain` y no en la clave. Así, `k = 1` y `k ≥ 2` coinciden en cuál es el mejor.
- **Parámetros:** se guardan en `__init__` sin validar. Cada selector expone `validate()`, que tira `ValueError` con mensaje claro; `fit` lo llama una vez (aunque la raíz termine siendo hoja) y `probabilities` también. `select` no valida, para no repetirlo en cada nodo. `__repr__` con los parámetros, como `BestSplitSelector`. Sin estado mutable: el mismo objeto sirve para varios árboles.

---

## 3. Cambio en `CandidateSplits`

Se agrega un escalar `weight_fraction: float = 1.0` = `W_t / W_raíz` (peso del nodo sobre el peso total de las filas con peso > 0). Lo calcula el builder, que ya tiene los dos valores, y lo pasa a `node_candidate_splits`. `concatenate` no lo concatena (no es un array): se fija después con `dataclasses.replace`.

Lo usa solo la variante `scale="weight"` (§4.1). Los campos de nodo se listan en `CandidateSplits.NODE_FIELDS`; `concatenate(parts, weight_fraction=...)` y `take(indices)` los conservan. No cambia ningún otro campo y `test_equivalence_sklearn.py` tiene que seguir en verde sin cambios.

**Filtro por `min_impurity_decrease`** ([0012](../../docs/decisions/0012-filtrar-cortes-por-min-impurity-decrease.md)): si es > 0, el builder le pasa al selector solo los candidatos cuya mejora lo cumple, para que un selector aleatorio no corte la rama al sortear un corte que no pasa.

---

## 4. Selectores

### 4.1 `GainWeightedSelector(temperature, top_k=None, top_p=None, scale="max")`

Sobre los candidatos con ganancia positiva (`P`, §2):

1. **Puntaje** `s_i`:
   - `scale="max"` (**principal**, 0008): `s_i = g_i / max_{j∈P} g_j`, en `(0, 1]`.
   - `scale="weight"` (**secundaria declarada**, 0008): `s_i = weight_fraction · g_i`. Es proporcional a la reducción total de impureza del corte; T está en las mismas unidades que `feature_importances_` sin normalizar. Precisa 0008: se usa la fracción `W_t / W_raíz` en vez de `W_t` para que la grilla de T no dependa del tamaño del dataset.
2. **Softmax** `q_i ∝ exp((s_i − max s) / T)`.
3. **Top-k** (si `top_k` no es `None`): se quedan los `top_k` de mayor `q` (desempate §2); se renormaliza.
4. **Top-p** (si `top_p` no es `None`): ordenados por `q` descendente, se queda el prefijo más corto cuya suma alcanza `top_p` (`cumsum >= top_p − 1e-12`, siempre al menos uno); se renormaliza.

El orden top-k → top-p es el de los LLM. Con `top_k=None, top_p=None` no hay truncamiento.

- **`temperature` es obligatorio, sin valor por defecto.** Con `scale="max"` los puntajes están en `(0, 1]`, así que con T = 1 el mejor corte pesa a lo sumo e ≈ 2.7 veces el peor y, con cientos de candidatos, el sorteo es casi uniforme; con `scale="weight"` la escala útil es otra, varios órdenes más abajo. Un valor por defecto escondería eso. El rango de T se calibra con el piloto del §8.
- **Parámetros válidos:** `temperature` real ≥ 0 y finito; `top_k` entero ≥ 1 o `None`; `top_p` real en `(0, 1]` o `None`; `scale` en `{"max", "weight"}`.
- **T = 0** → `BestSplitSelector` (§2), ignorando `top_k`, `top_p` y `scale`.
- **Límites que los tests verifican** (§6.1): T → ∞ con `top_k=top_p=None` da uniforme sobre `P` (**no es ExtraTrees**, 0010); `top_k=1` da el argmax de `gain` (sin empates); `top_p=1` = sin truncar; con `scale="max"`, multiplicar todas las ganancias por `c > 0` no cambia `probabilities`.

### 4.2 `DietterichSelector(k=20)`

Uniforme entre los `k` candidatos de mayor ganancia dentro de `P` (desempate §2); si `|P| < k`, uniforme sobre `P`. Selección plana: cada umbral es un candidato, como en R3.

- `k` entero ≥ 1. `k = 1` → `BestSplitSelector` (§2).
- **Fuente:** preprint del autor, §1: *"computes the 20 best splits (among those with non-negative information gain ratio) and then chooses uniformly randomly among them"*. No hay código público.
- **Reglas nuestras** ([0013](../../docs/decisions/0013-fidelidad-de-dietterich-y-multinomial-rf.md)): solo ganancia > 0 (R3 admite gain ratio = 0); `|P| < k` y los empates no están en R3.
- **Diferencias con R3**, que van al paper (lista completa en 0013): C4.5 con gain ratio y cortes múltiples, poda, sin bootstrap; acá es Gini, cortes binarios y lo que el bosque decida en la fase 3.

### 4.3 `MultinomialSelector(b1=10.0, b2=10.0)`

Dos etapas, como R4 (§"Method" en `02-literature.md`; código oficial `github.com/jiawangbai/Multinomial-Random-Forest`, commit `6378b99`, `Tree.py` y `utils.py`), sobre **todos** los candidatos del nodo, incluidos los de ganancia nula, como en el original. Las ganancias ≤ `ZERO_GAIN` se toman como 0 (0013).

1. Para cada atributo `j` presente: `G_j = max` de sus ganancias. `Î_j = (G_j − min G) / (max G − min G)` entre atributos. Atributo con `softmax((b1/2) · Î)`.
2. Dentro del atributo elegido: `Î_i` = min-max de las ganancias de sus umbrales. Umbral con `softmax((b2/2) · Î)`.
3. Si `max − min ≤ ZERO_GAIN` en una etapa (incluye un solo atributo o un solo umbral), esa etapa es uniforme. El código oficial usa `max == min`; la tolerancia es nuestra (0013).
4. **RNG:** dos `rng.random()`, primero el atributo (atributos en orden de primera aparición en el orden canónico) y después el umbral (orden canónico dentro del atributo), cada una invirtiendo la acumulada como en §2.

- `b1`, `b2` reales ≥ 0 y finitos. `b1 = b2 = 0` → uniforme por atributo y después uniforme por umbral.
- Si **todas** las ganancias son nulas → `BestSplitSelector` (§2), igual que los otros: sin esto el bosque no reproduciría a RF en esos nodos.
- `probabilities` devuelve la probabilidad conjunta `p(atributo) · p(umbral | atributo)`.
- No hay límite voraz exacto: `b → ∞` reparte entre empatados. El control contra RF se hace con `GainWeightedSelector(temperature=0)`, no con este.
- **Consecuencia de incluir los nulos** (como el original): con cortes útiles en el nodo, puede elegir uno de ganancia 0 y el builder lo hace, así que los árboles pueden salir más profundos que con los otros selectores. El diagnóstico del §5 y la profundidad de los árboles lo muestran; no se corrige porque es parte del método que se compara.
- **Factor `B/2`**, como R4 y su código; R6 escribe `softmax(B·Î)`, así que sus valores equivalen a la mitad de los nuestros (0013).
- **Diferencias con R4** fuera del selector (sin bootstrap ni `max_features`, mitad de los datos para la estructura, parada por puntos de estimación, cortes "igual a" en atributos discretos): ver 0013 y los no-objetivos (§0).

---

### 4.4 `GainWeightedSelector(..., local_maxima=False)` — variante de máximos locales (Q3, [0021](../../docs/decisions/0021-maximos-locales.md))

Agregado el 2026-12-05, después de cerrar la fase 2. Con `local_maxima=True`, antes del paso 1 de §4.1 se descartan los candidatos que no son máximos locales de la ganancia dentro de su atributo:

- Dentro de un atributo, los candidatos en orden canónico (umbral ascendente) forman una secuencia; los vecinos con la misma `weighted_child_impurity` forman una meseta.
- Una meseta es máximo local si su clave es estrictamente menor que la de las mesetas vecinas del mismo atributo; el borde del atributo cuenta como vecino peor. De cada meseta máxima queda su primer candidato (el menor umbral).
- Los vecinos incluyen los candidatos de ganancia nula; después se aplica la regla de ganancia positiva (§2).
- El mejor corte del nodo siempre sobrevive: T = 0 sigue siendo `BestSplitSelector`, y `g_max` del puntaje `scale="max"` no cambia.
- `local_maxima` tiene que ser `bool` (`validate`). Con `False` el selector es exactamente el de §4.1.
- Tests: `tests/test_local_maxima.py` (máscara a mano con picos, mesetas y bordes; atributos separados; distribución exacta; top-p después del filtro; el mejor corte sobrevive, con hypothesis; T = 0 da el árbol de `BestSplitSelector`).

## 5. Diagnóstico por nodo (0009)

El árbol registra, para cada nodo, dos arrays `intp` nuevos en `Tree`:

- `n_candidates`: cantidad de candidatos que encontró el splitter en el nodo, **antes** del filtro por `min_impurity_decrease` del §3 (0009 mide los umbrales que el atributo tenía en el nodo; con `min_impurity_decrease = 0`, que es el valor por defecto, coincide con lo que ve el selector);
- `n_feature_candidates`: cuántos de ellos son del atributo elegido.

En las hojas valen `-1`, como `feature` en sklearn. Se llenan para **todos** los selectores (incluido `BestSplitSelector`), así la fase 4 compara la misma medida entre métodos. No entran en las comparaciones campo por campo contra sklearn.

---

## 6. Tests

### 6.1 Distribución exacta (`test_selector.py`)
Con `CandidateSplits` armados a mano (helper `make_candidates` ampliado con `feature`, `gain` y `weight_fraction`):

- `probabilities` suma 1, es ≥ 0 y vale 0 en los candidatos nulos cuando hay positivos (los tres selectores, salvo §4.3).
- Todos nulos → one-hot en el índice de `BestSplitSelector`; `m = 0` → `select` devuelve `None`.
- `GainWeightedSelector`:
  - valores calculados a mano para un caso chico con cada combinación (sin truncar, top-k, top-p, top-k + top-p) y las dos `scale`;
  - invariancia a escala con `scale="max"` y dependencia de `weight_fraction` con `scale="weight"`;
  - T = 1e-9 sin empates → one-hot en el máximo; T = 1e9 → uniforme sobre `P` (`atol = 1e-6`);
  - `top_k=1` → argmax; `top_p=1.0` → igual a sin truncar; `top_p` muy chico → solo el máximo;
  - truncar nunca deja la distribución vacía;
  - parámetros inválidos → `ValueError`.
- `DietterichSelector`: con `k ≥ |P|` uniforme sobre `P`; con `k < |P|` uniforme sobre los k mejores; desempate en el borde por orden canónico.
- `MultinomialSelector`: caso a mano de dos etapas; `b1 = b2 = 0`; etapa degenerada (`max == min`) uniforme; los nulos tienen probabilidad > 0 cuando hay positivos.
- Con `hypothesis`: para ganancias aleatorias (incluidos ceros, empates y valores ~1e-17), `probabilities` es finita, suma 1 y respeta las reglas de §2.

### 6.2 `select` muestrea de `probabilities` (`test_selector_sampling.py`)
Para cada selector y 3–4 configuraciones fijas: 20 000 llamadas a `select` con `default_rng(0)` y test chi-cuadrado contra `probabilities` con `p > 1e-3`. Semilla fija, así que es determinista; si falla, se investiga, no se cambia la semilla (como en la decisión 0006). Además: cada `select` que sortea consume exactamente una `rng.random()` (dos en `MultinomialSelector`), comparando el estado del RNG contra uno que hizo esas llamadas.

### 6.3 Integración (`test_tree_builder.py`, `test_classifier_api.py`)
- **Límite exacto:** `GainWeightedSelector(temperature=0)` y `DietterichSelector(k=1)` dan un árbol **idéntico campo por campo** al de `BestSplitSelector` con el mismo `random_state`, con `max_features=None` y `"sqrt"`, en breast_cancer y en datos con empates.
- **Reproducibilidad:** misma semilla → árbol bit a bit igual, para cada selector.
- **Azar real:** con T = 1, dos semillas distintas dan árboles distintos en breast_cancer.
- `n_candidates` y `n_feature_candidates`: `-1` en hojas; en nodos internos `1 ≤ n_feature_candidates ≤ n_candidates`; con `d = 1`, iguales.
- API: `clone`, `cross_val_score` y la validación de parámetros en `fit` funcionan con cada selector nuevo (el proyecto no corre `check_estimator`).
- `test_equivalence_sklearn.py` sigue en verde **sin cambios**.

---

## 7. Performance

El costo del selector es chico frente al splitter. `benchmarks/bench_fit.py` ajusta `make_classification(10_000, 20)` con `GainWeightedSelector(temperature=1, top_p=0.9)`, mide el tiempo dentro de `select` y exige, sobre el mismo árbol, `fit / (fit − tiempo en select) < 1.5`, en la peor de las semillas 0, 1 y 2 ([0014](../../docs/decisions/0014-costo-del-selector-medido-sobre-el-mismo-arbol.md); reemplaza al objetivo original, "`fit` < 1.5× el de `BestSplitSelector`", que comparaba árboles de distinto tamaño). Dietterich y Multinomial se reportan sin objetivo. Si no se cumple, se perfila antes de tocar nada.

---

## 8. Hitos y criterio de "terminado"

| Hito | Entregable | Hecho cuando |
|---|---|---|
| M1 | `weight_fraction` en `CandidateSplits` + `GainWeightedSelector` | §6.1 de `GainWeightedSelector` y §6.2 en verde; equivalencia sin cambios |
| M2 | `DietterichSelector` y `MultinomialSelector` | §6.1 y §6.2 de ambos en verde |
| M3 | Diagnóstico por nodo + integración | §5 y §6.3 en verde |
| M4 | Benchmark, README, exports | §7 cumplido o desvío documentado; ejemplo de uso con un selector nuevo |

**Piloto de calibración (después del M1, antes del M2):** árboles sueltos (no bosques) con `GainWeightedSelector` sobre datos sintéticos o de desarrollo, nunca los apartados para la evaluación final. Mide, en función de T y de la profundidad: candidatos efectivos (`1 / Σp²`), `g_max`, profundidad y cantidad de hojas. No mira error ni `ρ`. Sirve para fijar la grilla de T de cada escala y para verificar el supuesto de 0008 (la ganancia baja con la profundidad). Se registra con `experiment-log` como exploratorio.

**Definición de terminado (fase 2):** todo lo anterior en verde, CI verde, `STATUS.md` y el roadmap actualizados. La fase 3 (bosque) no empieza antes.

---

## 9. Instrucciones para quien implemente

- Por hitos y en orden; no avanzar con tests rojos.
- No tocar el builder más allá de §3 y §5, ni el splitter más allá de §3.
- Si algo de esta spec contradice una decisión (0008–0014), gana la decisión y se corrige la spec; si hay que cambiar una decisión, se escribe una nueva que la reemplace.
- Ninguno de estos selectores se evalúa mirando accuracy en datos reales durante esta fase: los tests son de corrección. Mirar resultados de bosques recién en la fase 4.
