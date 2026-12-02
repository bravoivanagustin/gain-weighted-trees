# 0013 — Dietterich solo sortea entre cortes con ganancia positiva; Multinomial RF sigue al código oficial salvo con todas las ganancias nulas

- **Estado:** Aceptada (2026-12-02).
- **Spec:** `.claude/specs/02-gain-weighted-selector.md` §4.2 y §4.3

## Contexto

Antes del M2 se contrastó la spec 02 con las fuentes originales de los dos métodos de comparación:

- **Dietterich (R3):** preprint del autor (`web.engr.oregonstate.edu/~tgd/publications/mlj-randomized-c4.pdf`, §1–§3). No hay código público: era una modificación de C4.5 Release 1. El texto dice: *"Our implementation computes the 20 best splits (among those with non-negative information gain ratio) and then chooses uniformly randomly among them. For continuous attributes, each possible threshold is considered to be a distinct split"*. No dice qué hacer con menos de 20 candidatos ni con empates, ni si se mantiene el filtro de C4.5 de "ganancia ≥ promedio".
- **Multinomial RF (R4):** código oficial de los autores (`github.com/jiawangbai/Multinomial-Random-Forest`, commit `6378b99`, `Tree.py` y `utils.py`) y fuente LaTeX de arXiv:1903.04003v3. La regla de selección coincide con la spec: Gini, ganancia sin normalizar, puntaje del atributo = su mejor ganancia, min-max, `softmax((B/2)·Î)`, etapa uniforme si `max == min` (`max_min_normalization` devuelve ceros) y cortes con ganancia 0 incluidos. Si **todas** las ganancias son 0, el código sortea un corte uniforme (las dos etapas quedan degeneradas); no tiene caso especial. R6 (Chen et al., 2024) no publicó código y escribe `softmax(B·Î)`, sin el `/2`.

## Decisión

1. **Dietterich: solo cortes con ganancia > `ZERO_GAIN`.** El original admite los de gain ratio = 0, así que en un nodo con menos de 20 cortes útiles completaría el top-20 con cortes que no separan nada (con 5 útiles y 15 nulos, el 75 % de las veces). Acá se sortea uniforme entre los útiles, con la misma regla de ganancias nulas que el resto de los selectores (0010).
2. **Reglas propias de Dietterich, que se documentan como nuestras y no como de R3:** si `|P| < k`, uniforme sobre `P`; los empates en el borde del top-k se resuelven por orden canónico (spec 02, §2).
3. **Multinomial RF: igual al código oficial**, con dos agregados nuestros: (a) con todas las ganancias nulas se elige como `BestSplitSelector` (0010), no un corte al azar; (b) la tolerancia de 0011: ganancias ≤ `ZERO_GAIN` cuentan como 0 y una etapa con `max − min ≤ ZERO_GAIN` es uniforme, para que el ruido de redondeo (~1e-17) no se estire a `[0, 1]` por la normalización min-max.
4. **El factor es `B/2`**, como R4 y su código. Los valores de R6 se convierten (`B_R6 = B_R4 / 2`) cuando se citen.

## Por qué

- Las diferencias entre métodos tienen que salir de la regla de sorteo y no de cómo cada uno trata los nodos sin cortes útiles.
- Un baseline debilitado por un detalle de implementación es una objeción fácil para un revisor; conviene comparar contra la versión razonable y declarar la diferencia.
- Con Gini y cortes binarios, la ganancia 0 no juega el mismo papel que el gain ratio 0 de C4.5 con cortes múltiples, así que la versión literal tampoco sería una réplica exacta.

## Diferencias con los originales que van al paper (no son del selector)

- **R3:** C4.5 Release 1 con gain ratio y cortes múltiples en atributos discretos; poda con confianza 0.10 decidida por dominio mirando el test; sin bootstrap; 200 árboles con voto (sin pesos, por lo que se infiere del texto).
- **R4:** sin bootstrap ni `max_features`; cada árbol separa los datos en mitad para la estructura y mitad para las hojas; deja de cortar un hijo con ≤ k puntos de estimación; atributos discretos con cortes "igual a / distinto de"; semillas no reproducibles (`np.random.seed()` sin argumento).

## Alternativas descartadas

- **Dietterich literal (admitir ganancia 0 en el top-k):** agrega cortes inútiles justo en los nodos chicos y confunde la comparación.
- **Multinomial RF sorteando un corte uniforme con todas las ganancias nulas:** rompería la regla común de 0010 sin que eso sea parte del método que se quiere comparar.
- **Multinomial RF sin tolerancia:** dos cortes empatados que difieren por redondeo recibirían `e^{B/2}` veces más peso uno que otro.
