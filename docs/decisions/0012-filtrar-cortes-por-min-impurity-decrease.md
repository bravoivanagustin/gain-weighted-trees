# 0012 — Con `min_impurity_decrease > 0`, el selector solo ve los cortes que lo cumplen

- **Estado:** Aceptada (2026-12-02).
- **Spec:** `.claude/specs/02-gain-weighted-selector.md` §3

## Contexto

sklearn elige el mejor corte y, si su mejora ponderada no llega a `min_impurity_decrease`, el nodo es hoja. El builder de la fase 1 hacía lo mismo con el corte que devolviera el selector. Con un selector aleatorio eso cambia la regla de parada: si sortea un corte malo que no pasa el umbral, el nodo queda hoja aunque otros cortes lo pasen. Los árboles salen más chicos por azar y con una regla distinta a la de CART/RF con los mismos hiperparámetros, lo que confunde el error de cada árbol y `ρ`. Lo encontró el `/code-review` del M1 de la fase 2.

## Decisión

Si `min_impurity_decrease > 0`, el builder calcula la mejora de todos los candidatos (misma fórmula y orden de operaciones que `impurity_improvement` de sklearn) y le pasa al selector solo los que la cumplen. Si ninguno la cumple, el nodo es hoja. El chequeo posterior al corte elegido se mantiene. Con `min_impurity_decrease = 0` no se filtra nada.

## Por qué

- La regla de parada vuelve a ser la misma para todos los selectores: un nodo se corta si **algún** corte cumple el umbral.
- Con `BestSplitSelector` es lo mismo que sklearn, salvo que el mejor corte y otro queden a distancia de redondeo del umbral, uno de cada lado. La verificación contra sklearn (`test_equivalence_sklearn.py`, que incluye una grilla de `min_impurity_decrease`) sigue en verde sin cambios.

## Alternativas descartadas

- **Documentarlo y dejarlo así:** el efecto confunde justo lo que la fase 4 mide.
- **Prohibir `min_impurity_decrease > 0` con selectores aleatorios:** limita sin necesidad; filtrar es barato.
