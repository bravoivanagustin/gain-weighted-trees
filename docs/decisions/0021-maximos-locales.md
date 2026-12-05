# 0021 — Variante de máximos locales (Q3): definición e implementación

- **Estado:** Aceptada (2026-12-05).
- **Spec:** `.claude/specs/02-gain-weighted-selector.md`, §4.4.
- **Preguntas de investigación:** Q3, H3.1 (`docs/project/01-questions.md` v1.0). Ver también [0009](0009-sorteo-plano-sin-corregir-umbrales.md).

## Contexto

Q3 se trabaja si H1.1 o H1.2 quedan inconclusas o se refutan. El piloto de desarrollo E005 apunta a eso, y los datasets apartados se evalúan una sola vez: para que H3.1 sea confirmatoria tiene que entrar en el diseño antes de congelarlo (decisión del usuario, 2026-12-05). La semilla de Q3: "de cada atributo solo se tenga en cuenta máximos locales de ganancia".

## Decisión

- **Parámetro nuevo** `local_maxima=False` de `GainWeightedSelector`. Con `True`, antes del softmax se descartan los candidatos que no son máximos locales de la ganancia dentro de su atributo; el resto de la familia (puntaje, T, top-p, `scale`) no cambia.
- **Máximo local:** dentro de un atributo, los candidatos en orden de umbral ascendente (el orden canónico, spec 01 §4.1) forman una secuencia. Se agrupan los candidatos vecinos con la misma clave en mesetas; una meseta es máximo local si su ganancia es estrictamente mayor que la de las mesetas vecinas del mismo atributo (un borde del atributo cuenta como vecino peor). De cada meseta máxima queda un solo candidato, el de menor umbral.
- **Clave:** `weighted_child_impurity` (menor = más ganancia), la misma de `BestSplitSelector` y de todos los rankings (spec 02 §2), no `gain`: dos cortes empatados pueden redondear distinto en `gain`.
- Los vecinos son los candidatos válidos del atributo, incluidos los de ganancia nula; después del filtro se aplica la regla común de ganancia positiva (§2).
- **Límites que se conservan:** el mejor corte del nodo siempre es máximo local (es el primero de su meseta y sus mesetas vecinas tienen clave mayor), así que T = 0 sigue siendo CART, `g_max` no cambia y el control contra RF vale igual. Un atributo binario o con un solo umbral aporta su único corte.
- **H3.1 se compara solo contra top-p** (decisión del usuario): top-k quedó fuera de la grilla de Q1 y tampoco entra acá.

## Por qué

- Es la variante tal como la planteó el usuario: elimina los umbrales vecinos de un buen corte, que son casi el mismo corte repetido (el sesgo que 0009 dejó sin corregir a propósito).
- Como filtro previo al softmax, la variante es la misma familia con un conjunto de candidatos distinto: la comparación con el sorteo plano aísla el efecto de sacar a los vecinos.
- Una meseta es un mismo corte para los datos del nodo; contarla una vez es lo coherente con "solo máximos locales". El menor umbral es el que elige sklearn dentro de un atributo.

## Alternativas descartadas

- **Máximos locales con suavizado o ventana** (por ejemplo, el mejor de cada ventana de w umbrales): agrega una perilla más a la variante y se aleja de la idea original.
- **Comparar por `gain`:** ver "Clave".
- **Contar todos los candidatos de una meseta:** devuelve el peso extra de los cortes repetidos que la variante quiere sacar.
- **Implementarla como selector aparte:** duplicaría el softmax, top-p y `scale`; un parámetro deja una sola implementación.
