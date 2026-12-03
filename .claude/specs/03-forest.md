# SPEC — Bosque propio: bootstrap como pesos + `max_features` + selector (fase 3)

## 0. Contexto y objetivo

Las fases 1 y 2 dejaron un árbol CART verificado contra sklearn y los selectores que lo vuelven aleatorio. La fase 4 (`docs/project/04-design.md`, decisión [0016](../../docs/decisions/0016-protocolo-de-medicion-y-rho.md)) entrena bosques de M = 100 árboles y necesita, de cada uno, la predicción de **cada árbol** sobre el test, no solo la del bosque: con eso se calculan la varianza dentro del bosque, ρ̄ y el error de cada árbol (`analysis/forest_decomposition.py`).

**Objetivo de esta fase:** un `RandomForestClassifier` propio que:

1. pase el bootstrap como **pesos** (decisión [0002](../../docs/decisions/0002-pesos-enteros-y-bootstrap.md)) y acepte cualquier selector de la fase 2;
2. con `BestSplitSelector` (o `GainWeightedSelector(temperature=0)`) **reproduzca a `sklearn.ensemble.RandomForestClassifier` en distribución**, tanto en accuracy como en las cantidades del mecanismo (ρ̄, varianza del bosque, error de cada árbol). Es el prerrequisito del diseño: sin este control no se corre nada que cuente;
3. entregue las probabilidades de cada árbol en un array `(M, n, C)`;
4. sea reproducible y dé el **mismo bootstrap** a todos los métodos con la misma semilla ([0017](../../docs/decisions/0017-semillas-del-bosque.md)).

### No-objetivos (fase 3)
- **ExtraTrees propio.** La fase 4 usa `sklearn.ensemble.ExtraTreesClassifier` (0016). Responde lo que dejó abierto la spec 02 (§0): no hace falta en nuestro bosque.
- **`n_jobs` y paralelismo dentro del bosque.** El runner de la fase 4 paraleliza por bosque (un proceso por configuración y conjunto de entrenamiento), y con 2 núcleos eso alcanza. 0017 deja la puerta abierta para paralelizar por árbol sin cambiar resultados.
- **`max_samples`, `oob_score`, `class_weight`, `warm_start`, `sample_weight` en `fit`, `feature_importances_` del bosque.** Ninguno lo usa el diseño. `fit(X, y)` sin `sample_weight`: el único peso es el del bootstrap.
- **Regresión.**
- **El runner de experimentos, los generadores sintéticos y el protocolo de 0016.** Son de la fase 4. Esta fase solo usa `analysis/forest_decomposition.py` para el control del §5.3.

---

## 1. Archivos

```
src/gwtree/
├── forest.py         # RandomForestClassifier
└── __init__.py       # + RandomForestClassifier
tests/
├── test_forest.py               # §5.1 y §5.2
└── test_forest_vs_sklearn.py    # §5.3 (controles contra sklearn; la grilla grande, slow)
benchmarks/bench_fit.py          # + bosque (§6)
```

README: ejemplo de uso con un bosque y un selector; "Known differences" agrega que los números aleatorios no son los de sklearn (0017).

---

## 2. API pública

```python
class RandomForestClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators: int = 100,
        *,
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | Literal["sqrt", "log2"] | None = "sqrt",
        bootstrap: bool = True,
        random_state: int | np.random.Generator | None = None,
        selector: SplitSelector | None = None,   # None -> BestSplitSelector()
    ): ...

    def fit(self, X, y) -> Self
    def predict_proba(self, X) -> np.ndarray          # (n, C): promedio de los árboles
    def predict(self, X) -> np.ndarray                # classes_[argmax], empates al primero
    def tree_proba(self, X) -> np.ndarray             # (M, n, C) float64: cada árbol
```

- Los parámetros y sus defaults son los de `sklearn.ensemble.RandomForestClassifier` en lo que comparten. `max_features="sqrt"` es `max(1, int(sqrt(d)))`, o sea **piso**, como en sklearn y en nuestro árbol. El diseño usa `⌈√d⌉` y lo pasa como entero.
- Atributos después de `fit`: `estimators_` (lista de `DecisionTreeClassifier` de `gwtree`), `classes_`, `n_classes_`, `n_features_in_` (y `feature_names_in_` si corresponde), como sklearn.
- `__init__` solo guarda parámetros. `fit` valida los parámetros (`_parameter_constraints`, como el árbol, más `n_estimators ≥ 1` y `bootstrap` booleano), valida `X` e `y` y llama a `selector.validate()` si existe. Cada árbol repite la validación de su propio `fit`: es barata frente al árbol y evitarla obligaría a tocar el árbol (§8).
- Los atributos ajustados se asignan recién cuando están todos los árboles: un `fit` que falla deja el bosque sin ajustar.
- `predict_proba(X)` suma las probabilidades árbol por árbol y divide por M, como sklearn, sin armar el array `(M, n, C)`. Coincide con `tree_proba(X).mean(axis=0)` salvo redondeo. Las identidades de 0016 se calculan sobre `tree_proba`, así que salen todas del mismo array.

---

## 3. `fit`

1. Valida y codifica: `classes_, y_enc = np.unique(y, return_inverse=True)`; `X` a float32 C-contiguo.
2. `rng = np.random.default_rng(random_state)`; `children = rng.spawn(n_estimators)` (0017). Con un `Generator` como `random_state`, `spawn` avanza su contador de hijos y no su secuencia de números: dos `fit` seguidos dan bosques distintos y dos copias del mismo `Generator` dan el mismo bosque.
3. Para cada árbol t, con `g = children[t]`:
   - si `bootstrap`: `indices = g.integers(0, n, size=n)`; `w = np.bincount(indices, minlength=n).astype(float64)`; si no, `w = ones(n)`;
   - `tree = DecisionTreeClassifier(<parámetros del árbol>, random_state=g, selector=selector)`; `tree.fit(X, y_enc, sample_weight=w)`.
4. Los árboles reciben **todas** las filas (las de peso 0 quedan fuera del árbol, 0002) e `y` codificada, igual que `_parallel_build_trees` de sklearn. Por eso cada árbol tiene `classes_ = arange(C)` aunque su bootstrap no tenga alguna clase; esa columna vale 0 en sus hojas y `tree_proba` queda alineada sin reindexar.

Reglas:
- El bootstrap es lo **primero** que consume `g` y su consumo es fijo (n enteros). Así no depende del selector, de `max_features` ni de los datos más allá de n.
- El mismo objeto `selector` sirve para todos los árboles (los selectores no tienen estado, spec 02 §2).
- Nada de filas repetidas, ni siquiera como optimización.

---

## 4. Rendimiento

Sin optimizar (0007): el costo está en el árbol. `tree_proba` aplica cada árbol una vez (`M` llamadas a `apply` + indexar `value`).

---

## 5. Tests

### 5.1 Unidad (`test_forest.py`)
- **Bootstrap como pesos:** reconstruyendo el hijo t con `np.random.default_rng(seed).spawn(M)[t]`, `estimators_[t].tree_.weighted_n_node_samples[0] == n` y el peso de cada fila coincide con `bincount`. Con `min_samples_leaf = 5`, cada hoja tiene ≥ 5 **filas distintas** (con filas repetidas no se cumpliría).
- **Bootstrap común (0017):** con la misma semilla, el bootstrap del árbol t es igual en bosques con `BestSplitSelector`, `GainWeightedSelector(0.1)`, `MultinomialSelector()` y con `max_features` distintos.
- **Prefijos estables:** los primeros 10 árboles de un bosque de 30 son bit a bit los de uno de 10.
- **Reproducibilidad:** misma semilla → `tree_proba` bit a bit igual; con un `Generator` como `random_state`, cada `fit` lo avanza (como el árbol).
- **Límite exacto:** con la misma semilla, `GainWeightedSelector(temperature=0)` y `DietterichSelector(k=1)` dan bosques **idénticos árbol por árbol** (campo por campo) al de `BestSplitSelector`, con `max_features` en {`None`, `"sqrt"`}.
- **`bootstrap=False`, `max_features=None`, `BestSplitSelector`:** todos los árboles predicen lo mismo en datos sin empates de ganancia entre atributos (un solo atributo).
- **Salidas:** `tree_proba` tiene forma `(M, n, C)`, cada fila suma 1, y `predict_proba` es su promedio; `predict` devuelve etiquetas originales (strings incluidos) y desempata hacia la primera clase. Una clase ausente del bootstrap de un árbol aparece como columna de ceros en ese árbol.
- **API:** `clone`, `cross_val_score`, `get_params`/`set_params`, `n_features_in_`, `feature_names_in_` con un DataFrame, error al predecir antes de `fit` o con otra cantidad de atributos, parámetros inválidos → `ValueError` (incluido un selector inválido, aunque el árbol tenga un solo nodo).

### 5.2 Equivalencia árbol por árbol contra sklearn (`test_forest_vs_sklearn.py`)
Para cada árbol de nuestro bosque con `BestSplitSelector`, se entrena `sklearn.tree.DecisionTreeClassifier` con **los mismos pesos** (los del bootstrap reconstruido) y se aplican las capas de la fase 1 (spec 01 §7.2), reutilizando los helpers de `test_equivalence_sklearn.py`:
- con un solo atributo, cada árbol es **idéntico** al de sklearn (capa 1);
- con varios atributos y `max_features=None`, cada nodo pasa el control nodo por nodo (capa 2).

Esto verifica que el bosque arma bien el bootstrap y le pasa bien los parámetros al árbol; la capa 3 del bosque es §5.3.

### 5.3 Control "T = 0 reproduce RF" en distribución (`test_forest_vs_sklearn.py`, marca `control`)
Nuestro bosque con `GainWeightedSelector(temperature=0)` contra `sklearn.ensemble.RandomForestClassifier`, con los mismos `n_estimators`, `max_features`, `min_samples_leaf` y `bootstrap=True`. Comparación pareada: con S = 30 semillas, `d_s = métrica_nuestra − métrica_sklearn`. Pasa si `|mean(d)|` es a lo sumo `t_{1 − α/(2m), S−1}` errores estándar, con α = 0.01 para todo el conjunto y m = 92 comparaciones (~4.6 errores estándar; decisión [0018](../../docs/decisions/0018-margen-de-los-controles-del-bosque.md), que extiende [0006](../../docs/decisions/0006-criterio-capa-3.md)). Cada semilla fija la partición, compartida por los dos bosques. Datos: `load_iris`, `load_breast_cancer`, `load_wine` y `make_classification(n_samples=600, n_features=20, n_informative=5, random_state=s)`. **Nunca** los datasets del proyecto (0015).

1. **Predicción** (partición `train_test_split(test_size=0.3, stratify=y, random_state=s)`, M = 100), con `max_features` en {`"sqrt"`, `None`} y `min_samples_leaf` en {1, 5}: accuracy y Brier del bosque en test; profundidad media, hojas medias y Brier medio de los árboles. 80 comparaciones.
2. **Mecanismo** (solo `"sqrt"` y `min_samples_leaf = 1`, en breast_cancer y `make_classification`): el protocolo de 0016 en chico. Con semilla s, un tercio de test estratificado y el resto como pool; K = 10 conjuntos de entrenamiento de la mitad del pool sin reposición (semillas s·100 + k), M = 50; `summarize` de `analysis/forest_decomposition.py` sobre los dos bosques. Se comparan ρ̄, σ², V_M y el Brier de cada árbol, y `check_identities` tiene que pasar en los dos. 8 comparaciones.
3. **Árbol por árbol con los mismos pesos** (breast_cancer y wine; 200 particiones × 20 árboles, `max_features=None`): nuestro árbol y el de sklearn con el mismo bootstrap, donde solo puede diferir el desempate entre cortes de igual ganancia. Brier en test y cantidad de hojas. Los árboles de una partición comparten los datos, así que la unidad es la partición: se promedian sus 20 diferencias y el test va sobre las 200 medias. 4 comparaciones.

Con las semillas fijas el test es determinista. Si todas las diferencias de una métrica son iguales, pasa solo si son 0 (un corrimiento constante es un sesgo, no ruido). Si falla, se investiga; no se cambian las semillas (0006). m se calcula en el test a partir de los datasets, la grilla y las métricas, así que sigue cualquier cambio. La historia de cómo se llegó a este margen (dos fallas aisladas con 3 errores estándar, investigadas) está en 0018.

Tardan ~20 minutos, así que `tests/conftest.py` los saltea salvo que `-m` los nombre: `uv run pytest -m control`. Se corren al cerrar el M2 y cada vez que cambie el bosque, el árbol o los selectores.

---

## 6. Benchmark

`benchmarks/bench_fit.py` agrega un bosque de 100 árboles con `BestSplitSelector` y `max_features=5` sobre `make_classification(1700, 20)`, el tamaño típico de un conjunto de entrenamiento del diseño, junto a `RandomForestClassifier(n_jobs=1)` de sklearn. **Objetivo: ≤ 10 s.** El presupuesto de 0016 supone ~0.1 s por árbol; un árbol suelto de ese tamaño tarda hoy ~0.04 s. Si no se cumple, se perfila y se revisa el presupuesto del diseño antes del piloto.

---

## 7. Hitos y criterio de "terminado"

| Hito | Entregable | Hecho cuando |
|---|---|---|
| M1 | `RandomForestClassifier` (`fit`, `predict_proba`, `predict`, `tree_proba`) | §5.1 en verde; equivalencia de la fase 1 sin cambios |
| M2 | Controles contra sklearn | §5.2 y §5.3 en verde, o desvío investigado y documentado |
| M3 | Benchmark, README, exports | §6 cumplido o desvío documentado; ejemplo de uso en el README |

Cada hito cierra con `/code-review` sobre sus cambios. **Definición de terminado (fase 3):** todo lo anterior en verde, CI verde, `STATUS.md` y el roadmap actualizados. Recién ahí se corre el piloto de la fase 4.

---

## 8. Instrucciones para quien implemente

- Tests primero, por hitos y en orden; no avanzar con tests rojos.
- No tocar el árbol, el splitter ni los selectores. Si el bosque necesita algo de ellos, se discute antes.
- Si algo de esta spec contradice una decisión (0002, 0006, 0016, 0017, 0018), gana la decisión y se corrige la spec.
- Los controles de §5 son de corrección: no son experimentos y no van al log. No se mira el rendimiento de la familia con T > 0 en esta fase, salvo los tests de unidad que solo verifican reproducibilidad y bootstrap común.
