# 0010 — Cortes con ganancia 0 y relación con ExtraTrees

- **Estado:** Aceptada (2026-12-02). Resuelve las preguntas 2 y 3 de `docs/open-questions.md`.
- **Spec:** `.claude/specs/02-gain-weighted-selector.md` (a escribir)

## Contexto

sklearn 1.8 solo vuelve hoja un nodo con candidatos si `split.improvement + EPSILON < min_impurity_decrease` (`sklearn/tree/_tree.pyx`, `DepthFirstTreeBuilder.build`). Con `min_impurity_decrease = 0`, que es el valor por defecto y el nuestro, eso nunca pasa: un nodo impuro se corta aunque el mejor corte tenga ganancia 0. Ejemplo: un XOR de cuatro puntos, donde cualquier corte de un solo atributo deja hijos 50/50 (ganancia 0), pero el nivel siguiente separa perfecto. Si no quedan candidatos (todos los atributos constantes en el nodo), sí es hoja.

Con el softmax de [0008](0008-softmax-normalizado-por-el-maximo.md), `g/g_max` es `0/0` si todas las ganancias son 0. Y si algunas son positivas, los cortes con ganancia 0 reciben probabilidad (`exp(0) = 1`), a diferencia de `gain^α`.

## Decisión

- **Todas las ganancias son 0:** se elige como `BestSplitSelector` (fase 1). Con T → 0 el selector reproduce la fase 1 también en este caso, que es lo que exige el control contra RF.
- **Algunas ganancias positivas:** los cortes con ganancia 0 se excluyen del sorteo, en las dos variantes de 0008. Un corte que no separa nada agrega azar sin información.
- En consecuencia, T → ∞ es uniforme entre los cortes con ganancia **positiva**. Eso **no** es ExtraTrees, que sortea un umbral uniforme en `[min, max]` por atributo y se queda con el mejor; la spec 02 y los resultados lo dicen explícitamente. ExtraTrees sigue siendo un método de comparación aparte.
- Qué cuenta como "ganancia 0" (igualdad exacta o tolerancia) se fija junto con la pregunta 5, con el mismo criterio que los empates.

## Alternativas descartadas

- **Hoja si todas las ganancias son 0:** el selector dejaría de reproducir la fase 1 y el control contra RF fallaría.
- **Sorteo uniforme entre todos si todas son 0:** también rompe el límite T → 0.
- **Incluir los cortes con ganancia 0 en el sorteo:** con T alta se llevan probabilidad sin aportar nada, y T → ∞ dependería de cuántos cortes inútiles tiene cada nodo.
