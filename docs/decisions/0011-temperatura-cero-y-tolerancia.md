# 0011 — T = 0 es `BestSplitSelector`; ganancias por debajo de 1e-12 cuentan como 0

- **Estado:** Aceptada (2026-12-02). Resuelve la pregunta 5 de `docs/open-questions.md`.
- **Spec:** `.claude/specs/02-gain-weighted-selector.md`

## Contexto

- **Estabilidad numérica.** Con la familia de [0008](0008-softmax-normalizado-por-el-maximo.md), los logits son `s_i / T` con `s_i` acotado, y el softmax se calcula restando el máximo: no hay desborde para ningún T > 0. El problema de `gain^α` con α grande ya no existe.
- **Empates en el límite.** El límite T → 0 del softmax reparte la probabilidad en partes iguales entre los **cortes** empatados en el máximo. `BestSplitSelector` es uniforme entre **atributos** empatados (por la permutación de `max_features`) y, dentro de un atributo, toma el umbral menor. Si A tiene 2 cortes empatados y B uno, el límite da 2/3 a A y la fase 1 da 1/2. Además, dos cortes empatados matemáticamente pueden diferir en el último bit de `gain`.
- **Ruido de redondeo.** `gain = G_t − wci/W` puede valer ~1e-17 cuando matemáticamente es 0. Sin tolerancia, ese ruido entra al sorteo como positivo y, si todo es ruido, dividir por `g_max` lo infla a 1.

## Decisión

- **T = 0 se define como `BestSplitSelector`**: el selector delega en él, no consume el RNG y el árbol es bit a bit el de la fase 1 con la misma semilla. El control "reproduce RF" de la fase 4 usa T = 0. Lo mismo vale para los selectores de comparación en su límite voraz cuando se pide explícitamente (spec 02).
- Para T > 0 se acepta que el límite T → 0⁺ difiera de la fase 1 en los empates; no se usa para ningún control.
- **Tolerancia:** `gain <= 1e-12` cuenta como ganancia 0 en [0010](0010-cortes-con-ganancia-cero.md). Es absoluta porque la impureza de Gini es menor que 1, y queda varios órdenes por encima del error de redondeo en float64 (~1e-16). Si una ganancia real menor que 1e-12 se trata como 0, el efecto es despreciable: ese corte no separa casi nada y, si hay otros positivos, igual tendría un peso mínimo en el sorteo.
- No se agrega tolerancia para empates entre ganancias positivas: con T > 0 el softmax es continuo, así que diferencias de un bit no cambian nada medible.

## Alternativas descartadas

- **Desempatar dentro del máximo igual que la fase 1 en el límite:** complica el selector para un caso que ningún control usa.
- **Aceptar la diferencia y comparar el límite en distribución:** pierde el control exacto, que es lo que distingue un bug de un efecto del método.
- **Igualdad bit a bit para "ganancia 0":** deja entrar el ruido de redondeo al sorteo.
