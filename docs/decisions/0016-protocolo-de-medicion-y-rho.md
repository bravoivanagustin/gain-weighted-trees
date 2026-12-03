# 0016 — Un solo protocolo de medición (pool 2m) y ρ como fracción de la varianza debida al conjunto de entrenamiento

- **Estado:** Aceptada (2026-12-03). Reemplaza el punto 3 de [0015](0015-datasets-y-apartados.md) (dos protocolos, A y B). Resuelve las preguntas abiertas 6 y 7.
- **Diseño:** `docs/project/04-design.md` (Notación, Shared setup, Development protocol).

## Contexto

En 0015 se previeron dos protocolos:

- **A**, de sesgo y varianza, para los 8 datasets grandes y los sintéticos;
- **B**, validación cruzada 10×10, para la accuracy en los 29.

Al escribir el diseño aparecieron tres problemas:

1. H1.1 pide a la vez la varianza del bosque y la accuracy. Si salen de protocolos distintos, se comparan cosas medidas en condiciones distintas y en conjuntos de datasets distintos.
2. ρ, σ² y la varianza del bosque necesitan varios conjuntos de entrenamiento independientes, y la validación cruzada no los da: los folds comparten 8/9 de las filas.
3. Hacía falta una definición de ρ. La de Breiman (R1) y la de R8 no coinciden entre sí, y ninguna hace exacta la fórmula `ρσ² + (1−ρ)σ²/M` del proyecto.

## Decisión

1. **Un solo protocolo para todos los datasets**, el de R21:
   - truncar a 5000 filas;
   - apartar un tercio como test fijo; el resto es el pool, de tamaño 2m;
   - sacar K = 20 conjuntos de entrenamiento de m filas, sin reposición;
   - entrenar un bosque de M = 100 árboles por conjunto, con el bootstrap adentro como pesos;
   - en los sintéticos, cada conjunto se genera (m = 300).

   La división en grupos A y B queda como dato descriptivo en `experiments/datasets.csv`, que está congelado.
2. **ρ̄ = v_L / σ²**, donde v_L es la varianza entre conjuntos de entrenamiento de la predicción media de un árbol, y σ² = v_L + la varianza dentro del bosque. Sobre el vector de probabilidades, se suma sobre clases y se agrega como cociente de sumas sobre los puntos de test. Es la ρ(x) de R16 (ec. 4.31) agregada.
3. **El error de cada árbol y del bosque se mide con Brier multiclase**; la accuracy se usa donde la pregunta dice "accuracy" (H1.1).
4. **Dietterich, Multinomial RF y la familia van sobre la misma base**: bootstrap y `max_features = ⌈√d⌉`. RF y ExtraTrees trazan su curva con `max_features`.
5. **Presupuesto:** hasta 12 configuraciones por método. Se estima en ~30 h con 2 núcleos para los apartados y ~15 h para desarrollo.

## Por qué

- Con un solo protocolo, la accuracy, la varianza, ρ y el error de cada árbol salen de los mismos bosques. Es más barato que A + B: 20 bosques por configuración contra 100 de la validación cruzada 10×10.
- Con esta ρ̄, la fórmula de varianza del proyecto vale **exactamente** sobre los estimadores. Además, Brier del bosque = Brier medio de los árboles − (M−1)/M · varianza dentro del bosque. Así la conexión entre "error de cada árbol", "ρ" y "varianza del bosque" es una identidad y no una aproximación, y el código la verifica.
- El cociente de sumas evita que los puntos con σ²(x) ≈ 0 dominen el promedio.
- Con todos los selectores sobre la misma base se comparan selectores, que es lo que pregunta Q1, y no detalles de implementación de cada paper.

## Alternativas descartadas

- **Mantener A y B:** los problemas 1 y 2.
- **ρ̄ de Breiman (R1) o de R8:** difieren entre sí (signo y cuadrado), están definidas sobre márgenes 0-1 y no hacen exacta la fórmula de varianza.
- **ρ como promedio de cocientes ρ(x):** inestable donde σ²(x) es casi 0, y la fórmula no vale para el promedio.
- **Correlación entre pares de árboles de un mismo bosque, sin varios conjuntos de entrenamiento:** mezcla la varianza debida a L con la debida a la semilla y no separa v_L.
- **Conjuntos de entrenamiento con reposición (como R2):** repiten filas, y las copias cuentan para `min_samples_leaf`. Es el mismo problema que el invariante "bootstrap como pesos".
- **Dietterich y Multinomial RF con sus bases originales** (sin bootstrap, o sin `max_features`): la comparación mezclaría el selector con la base.
