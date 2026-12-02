# 0008 — Familia principal: softmax sobre la ganancia normalizada por el máximo del nodo

- **Estado:** Aceptada (2026-12-02). Resuelve la pregunta 4 de `docs/open-questions.md`.
- **Spec:** `.claude/specs/02-gain-weighted-selector.md` (a escribir)
- **Preguntas de investigación:** Q1, H1.1, H1.2 (`docs/project/01-questions.md` v1.0)

## Contexto

La familia de Q1 tiene tres perillas: temperatura, top-k y top-p. Top-p necesita una distribución de probabilidad sobre los cortes, así que la forma natural es un softmax. Pero `softmax(g/T)` depende de las diferencias absolutas entre ganancias, no de los cocientes: sumar una constante a las ganancias no cambia nada, multiplicarlas sí. La ganancia del splitter (`G_t − (w_L·G_L + w_R·G_R)/W`) está acotada por la impureza del nodo, que baja al bajar en el árbol. Con T fija, el sorteo sería casi determinista en los nodos de arriba y casi uniforme en los de abajo, y T no tendría un significado único.

Ejemplo con T = 0.05 y un corte con la mitad de la ganancia del otro: con 0.10 contra 0.05 salen 73 % y 27 %; con 0.010 contra 0.005 salen 52 % y 48 %.

## Decisión

- **Variante principal** (la que sostiene las afirmaciones de H1.1 y H1.2): `p_i ∝ exp((g_i / g_max) / T)`, sobre **todos** los cortes candidatos del nodo, es decir, todos los umbrales de todos los atributos que tocaron por `max_features`. Top-k y top-p se aplican sobre esa distribución.
- **Variante secundaria, declarada antes de ver resultados de bosques:** `p_i ∝ exp(n_t · g_i / T)`, con `n_t` el peso de las muestras del nodo. `n_t · g_i` es proporcional a la reducción total de impureza, de modo que el sorteo es más parejo en los nodos chicos, donde las diferencias de ganancia son menos confiables. Es la alternativa que proponía la pregunta 4.
- Las dos se reportan siempre, salga como salga cada una. La secundaria cuenta en el presupuesto de ajuste de la familia (explicación alternativa (a) de H1.1): no se elige entre ellas mirando resultados.

## Por qué

- Dividir por `g_max` hace invariante a escala al softmax, como `gain^α` (que equivale a un softmax sobre `log g`), y T significa lo mismo en todos los nodos: cuánto se castiga estar lejos del mejor corte.
- T → 0 tiende al mejor corte, así que el control contra RF queda en el límite de la familia (los empates se tratan en la pregunta 5).
- Se diferencia de Multinomial RF (R4, R6 en `docs/project/02-literature.md`), que normaliza min-max: ahí el peor corte vale siempre 0 aunque sea casi tan bueno como el mejor, y el sorteo es en dos etapas y sin truncar.

## Alternativas descartadas

- **Normalizar por atributo:** deja con el mismo puntaje al mejor corte de cada atributo, aunque uno separe mucho mejor que otro. Pierde la información que la familia quiere usar y en la práctica es el sorteo en dos etapas de Multinomial RF, que ya es método de comparación.
- **Softmax sobre la ganancia sin escalar:** T no tiene un significado único entre nodos (ver Contexto).
- **Normalizar por la impureza del nodo padre:** conserva cuán bueno es el mejor corte en términos absolutos, pero mezcla ese efecto con el de la temperatura y T se interpreta peor. Queda en el parking lot como variante exploratoria.
- **Solo `gain^α`:** no tiene top-p natural y no permite la variante con `n_t`.
- **Probar varias normalizaciones y quedarse con la mejor:** es ajustar mirando resultados.

## Nota posterior (2026-12-02, piloto E001)

La justificación de "Contexto" es incorrecta en el mecanismo: con nuestra ganancia por nodo, `g_max` **no** baja con la profundidad (en E001 sube de 0.03–0.06 en la raíz a 0.10–0.21 a profundidad ≥ 6). Lo que baja es el peso del nodo (`weight_fraction`, de 1 a ~0.005). La decisión no cambia: `g_max` igual varía entre nodos (un factor 4–8), y dividir por él sigue siendo lo que hace que T signifique lo mismo en todos los nodos. La variante secundaria (`scale="weight"`) es la que hace el sorteo más parejo abajo, como se buscaba.
