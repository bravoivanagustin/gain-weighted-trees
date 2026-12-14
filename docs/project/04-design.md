---
doc: design
status: frozen
version: "1.1"
updated: 2026-12-14
---

# Experimental design

El porqué de las elecciones grandes (un solo protocolo, la definición de ρ, el presupuesto) está en [`docs/decisions/0016`](../decisions/0016-protocolo-de-medicion-y-rho.md). Acá va qué se mide, cómo y qué significa cada resultado.

## Notación

Para un dataset, sea x un punto de test e y su clase en one-hot. Cada árbol t, entrenado con el conjunto de entrenamiento L y la semilla θ, predice un vector de probabilidades p_{L,θ}(x): las proporciones de clase de su hoja. El bosque de M árboles promedia esos vectores: f_L(x) = (1/M) Σ_t p_{L,θ_t}(x). La distancia es la cuadrática sobre el vector, ‖a − b‖² = Σ_c (a_c − b_c)², o sea, la pérdida de Brier multiclase.

Se entrenan K bosques, uno por conjunto de entrenamiento L_1 … L_K, y todos se evalúan en el mismo test. Con eso, por punto de test:

- **varianza dentro del bosque:** W_k(x) = 1/(M−1) · Σ_t ‖p_{k,t}(x) − f_k(x)‖², que estima E_θ‖p − E_θ p‖² con L_k fijo;
- **varianza entre bosques:** B(x) = 1/(K−1) · Σ_k ‖f_k(x) − f̄(x)‖², con f̄(x) = (1/K) Σ_k f_k(x).

Promediando sobre los puntos de test, W̄ = media de W_k(x) y B̄ = media de B(x). Las cantidades que se reportan son:

| Cantidad | Estimador | Qué es |
|---|---|---|
| V_M (varianza del bosque) | B̄ | cuánto cambia la predicción del bosque al cambiar L |
| v_L (parte de L) | B̄ − W̄/M | varianza de E_θ p entre conjuntos de entrenamiento |
| σ² (varianza de un árbol) | v_L + W̄ | varianza de un árbol sobre L y θ |
| ρ̄ | v_L / σ² | fracción de la varianza de un árbol que se debe a L |

Con estas definiciones, V_M = ρ̄σ² + (1 − ρ̄)σ²/M **vale exactamente** (es la fórmula de `CLAUDE.md`). Además, el error de Brier del bosque es igual al error de Brier medio de los árboles menos (M−1)/M · W̄, como identidad sobre los mismos árboles (`analysis/forest_decomposition.py` lo verifica en cada corrida). ρ̄ es la ρ(x) de R16 (ec. 4.31) agregada como cociente de sumas sobre x y clases, no como promedio de cocientes: así la fórmula se cumple para el promedio y no hay puntos con σ²(x) ≈ 0 que la dominen.

## Operationalization
| Term | Measured as | Source |
|---|---|---|
| "varianza del bosque" | V_M = B̄: varianza entre los K bosques (uno por conjunto de entrenamiento, mismas semillas de árbol) de su vector de probabilidades, sumada sobre clases y promediada sobre el test. Con M = 100 | R16, R21; ours |
| "ρ" | ρ̄ = v_L / σ² (ver Notación): correlación entre dos árboles entrenados con el mismo L y semillas independientes, agregada como cociente de sumas sobre puntos y clases. Es la que hace exacta V_M = ρ̄σ² + (1−ρ̄)σ²/M. Ni la ρ̄ de Breiman (R1) ni la de R8, que además difieren entre sí | R16; ours |
| "error de cada árbol" | Brier multiclase medio de los árboles sueltos en el test, promediado sobre árboles y conjuntos de entrenamiento. Secundario: error 0-1 medio de los árboles | ours |
| "igual accuracy" | no inferioridad: la accuracy del bosque (0-1, argmax del promedio de probabilidades, promediada sobre los K bosques) no es peor que la de la referencia por más de δ = 0.5 puntos porcentuales (0019), confirmado con el ruido entre semillas de E004 (0020). Ver la regla de H1.1 | ours |
| "con el mismo error de cada árbol" | en el plano (error de cada árbol, ρ̄), se compara ρ̄ a igual error, interpolando linealmente la frontera de cada método dentro del rango de error que comparten | ours |
| "curva" | la frontera de Pareto (menor ρ̄ para cada error de cada árbol) de los puntos que traza un método con todas sus configuraciones, unida por segmentos | ours |
| "se superponen dentro del ruido" | la diferencia de ρ̄ entre fronteras, promediada sobre el rango compartido (Δρ), no difiere de 0 según el Wilcoxon de H1.2; sin un mínimo fijado de antemano (0019), eso se reporta como inconcluso, no como refutación | ours |
| "la mayoría de los datasets" | más de la mitad de las 22 unidades de evaluación: los 19 datasets apartados, con las dos mfeat apartadas promediadas en una unidad (F06), más los 4 generadores sintéticos | F06; ours |
| "presupuesto de ajuste" | hasta 12 configuraciones por método, fijadas en este documento (Shared setup); la configuración puntual de H1.1 se elige en los datasets de desarrollo con la misma regla para la familia y para RF | ours |
| "tamaño del árbol" | profundidad máxima y cantidad de hojas de cada árbol, promediadas por configuración | ours |

## Shared setup
- **Models / systems:** todos los bosques usan M = 100 árboles y el Gini, y difieren solo en lo que dice cada fila. Versiones: el commit que se taguee con este diseño (`gwtree`), scikit-learn 1.8, numpy 2.5.

  | Método | Base | Perilla (configuraciones) |
  |---|---|---|
  | RF (R1) | `gwtree`, bootstrap como pesos, `BestSplitSelector` | `max_features` ∈ m(d) |
  | ExtraTrees (R2) | `sklearn.ensemble.ExtraTreesClassifier` sin bootstrap, como el original | `max_features` ∈ m(d) |
  | Dietterich (R3) | `gwtree`, bootstrap, `max_features = ⌈√d⌉`, `DietterichSelector(k)` | k ∈ {2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 200} |
  | Multinomial RF (R4) | `gwtree`, bootstrap, `max_features = ⌈√d⌉`, `MultinomialSelector(b1 = b2 = b)` | b ∈ {0.3, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300} |
  | Familia (nuestra) | `gwtree`, bootstrap, `max_features = ⌈√d⌉`, `GainWeightedSelector` | `scale="max"`: T ∈ {0.03, 0.1, 0.3, 0.5, 1, 2}, más T ∈ {0.3, 1} con `top_p = 0.9`; `scale="weight"`: T ∈ {0.001, 0.003, 0.01, 0.03} (0020) |

  - H3.1 agrega dos métodos sobre la base de la familia: la variante de máximos locales (la misma grilla, `local_maxima=True`; 0021) y el control de top-p (3 configuraciones; 0022). No entran en H1.1 ni en H1.2.
  - m(d) son los valores distintos de {1, ⌈√d/4⌉, ⌈√d/2⌉, ⌈√d⌉, ⌈2√d⌉, ⌈d/8⌉, ⌈d/4⌉, ⌈3d/8⌉, ⌈d/2⌉, ⌈5d/8⌉, ⌈3d/4⌉, d}, recortados a [1, d]. Con d chico quedan menos de 12: es todo el espacio de la perilla.
  - La grilla de T de la familia sale de los pilotos de desarrollo E002–E004 (0020): con la grilla anterior, tomada de E001, la familia era casi igual a RF; con esta recorre el rango de ρ̄ de los competidores. Top-p va solo con T ≥ 0.3: con T baja el mejor corte ya acumula casi toda la probabilidad y top-p no cambia nada (en E002 sus puntos caían sobre los de `top_p = None`).
  - Las bases de Dietterich y Multinomial RF no son las originales (Dietterich no usaba bootstrap; Multinomial RF no usa `max_features`). Se ponen sobre la misma base que la familia para comparar selectores y no implementaciones (0016).
- **Compute:** VM aarch64 de 2 núcleos, NumPy puro. Hasta 126 000 árboles de `gwtree` por dataset (≤ 63 configuraciones × K = 20 × M = 100: 48 de Q1 y 15 de H3.1), más ExtraTrees de sklearn. Estimado con los tiempos del 2026-12-03 (~0.1 s por árbol con m ≈ 1700 filas y `max_features = ⌈√d⌉`; más con `max_features` grande): ~3 h por dataset y por núcleo. Son ~30 h con 2 núcleos para los 19 apartados (~40 h con H3.1) (los sintéticos, con m = 300, son baratos) y ~15 h para los 10 de desarrollo. Esto responde la pregunta abierta 7.
- **Tuning budget:** hasta 12 configuraciones por método, las de la tabla, iguales en todos los datasets. Para H1.1, RF y la familia eligen su configuración en cada dataset, con la misma regla: la mejor accuracy en validación (0023). La validación son las filas del pool que no entraron en cada L_k. Nada más se ajusta por dataset.
- **Inference settings:** `predict_proba` de cada árbol sobre el test y sobre la validación; el bosque promedia probabilidades, como sklearn.
- **Randomness:**
  - Partición test/pool de cada dataset: semilla 0, estratificada.
  - Conjuntos de entrenamiento: L_k con semilla k (k = 0 … 19).
  - Semilla del bosque: 1000 + k, la misma para todos los métodos y configuraciones con el mismo L_k (números aleatorios comunes, para que las diferencias sean pareadas).
  - Sintéticos: desarrollo con semillas < 10 000; evaluación con semillas ≥ 10 000.

## Development protocol
- **Protocolo de medición** (igual en todos los datasets, 0016):
  1. Se truncan los datos a 5000 filas con un submuestreo estratificado (semilla 0), como en 0015.
  2. Se aparta un tercio, estratificado, como test fijo. El resto es el pool, de tamaño 2m.
  3. Se sacan K = 20 conjuntos de entrenamiento de m filas, uniformes y sin reposición del pool, como en R21. El bootstrap de cada bosque va adentro, como pesos.
  4. Los sintéticos (R20) no tienen pool: cada L_k se genera con m = 300 (como R20 y R1) y el test tiene 3000 puntos.
  5. Los duplicados (F01) se dejan como están, también entre pool y test.
  6. Validación (0023): V_k son las m filas del pool que no están en L_k; en los sintéticos, m puntos nuevos con la semilla offset + 5000 + k. Solo sirve para elegir las configuraciones de H1.1.
- **Development and tuning use:**
  - los 10 datasets de desarrollo (`experiments/datasets.csv`, `split = dev`) y los sintéticos con semillas < 10 000;
  - allí se depura el código y se controla que las grillas cubran las curvas;
  - si las grillas no alcanzan (por ejemplo, la familia no llega a la zona de ρ de ExtraTrees), se cambian **antes** de congelar este documento.
- **Evaluación:** la lista congelada (`data/manifest.json`: `datasets`) separa los 19 apartados. Se evalúan **una vez**, con todas las configuraciones a la vez, después de congelar este documento y taguear el código. Los apartados no se cargan antes, salvo para verificar su hash.
- **Prerrequisito:** el bosque de la fase 3 tiene que pasar el control de su spec: con T = 0, el bosque reproduce a `RandomForestClassifier` en distribución. Sin eso no se corre nada que cuente.
- **Dry run:** 2026-12-03.
  - `analysis/forest_decomposition.py --self-test` genera probabilidades sintéticas con la estructura de una corrida (K = 20 bosques × M = 100 árboles × test × clases). Verifica las dos identidades de la Notación y que ρ̄ ordena bien un régimen dominado por L (ρ̄ = 0.96) y otro dominado por la semilla (ρ̄ = 0.03).
  - `analysis/compare_methods.py --self-test` arma 10 unidades de desarrollo y 23 de evaluación (con el par mfeat) en cuatro escenarios: efecto claro, sin efecto, varianza menor con accuracy perdida, y efecto chico y ruidoso. Emite el veredicto esperado en los cuatro (supported/supported, refuted/refuted, refuted/supported, inconclusive/inconclusive).
  - El dry run encontró un error en la regla de selección de H1.1, que se corrigió (ver Conditions de H1.1).
  - 2026-12-09, elección por unidad en validación (0023): los cinco escenarios de Q1 dan el veredicto esperado con elecciones ruidosas (la accuracy en validación tiene ruido propio).
  - 2026-12-06, H3.1 (0022): cuatro escenarios más: la variante abajo con el control igual al sorteo plano (supported), la variante arriba (refuted), la variante abajo pero el control más abajo todavía (refuted) y sin diferencia (inconclusive). El dry run mostró que unir el control con el sorteo plano en un solo frente tapaba el control, y se cambió antes de fijar la regla.
  - 2026-12-04, con las reglas sin mínimos efectos (0019): cinco escenarios (se agrega "más ρ y más varianza"). Sin diferencia, H1.1 da inconclusive (ya no refuted); un efecto chico y real da supported o inconclusive, nunca refuted.

## Hypotheses

### H1.1 — Hay configuraciones de la familia con menos varianza del bosque que RF e igual accuracy
- Status: confirmatory
- Data: desarrollo (solo para depurar y revisar las elecciones): los 10 datasets `dev` y los sintéticos con semillas < 10 000. Evaluación: 22 unidades (los 19 apartados, con mfeat-karhunen y mfeat-morphological promediadas en una unidad por F06, más twonorm, threenorm, ringnorm y waveform con semillas ≥ 10 000).
- Conditions: en cada unidad, una configuración de la familia (G*) contra una de RF (R*), las dos elegidas con **la misma regla** (0023):
  1. Para cada método, la configuración con mejor accuracy media del bosque en validación (V_k, promediada sobre los K = 20 conjuntos). Ante un empate queda la primera en el orden de la grilla.
  2. R* sale de las configuraciones de RF y G* de las de la familia, cada una con su presupuesto de 12.

  Así las dos están ajustadas como lo haría un usuario, con datos que no son el test. Que la elección sea simétrica evita el problema que encontró el primer dry run, donde elegir R* solo por accuracy y G* por varianza hacía ganar a una familia idéntica a RF. Esta regla reemplaza la elección única en los 10 datasets de desarrollo (v0.2–v0.3), que en E005 eligió una familia casi igual a RF.
- Baselines: RF (R1), con su `max_features` elegido en cada unidad con la misma regla y el mismo presupuesto. Las demás comparaciones son de H1.2.
- Metric: por unidad, r = V_M(G*)/V_M(R*) − 1 (cambio relativo de la varianza del bosque) y a = acc(G*) − acc(R*) (en puntos porcentuales).
- Secondary metrics: Brier del bosque, varianza 0-1 de Kohavi–Wolpert (R21), ρ̄, σ², error de cada árbol, tamaño del árbol.
- Evaluation scheme: el protocolo de medición (pool 2m, K = 20, test fijo). La unidad de remuestreo es el dataset.
- Repetitions: por unidad, K = 20 bosques de M = 100 árboles, con las mismas semillas para G* y R*. Cada métrica se agrega primero dentro de la unidad (promedio sobre los K bosques y el test) y después se compara entre unidades. La unidad mfeat es el promedio de sus dos datasets.
- Test: Wilcoxon de rangos con signo unilateral sobre r, y Hodges–Lehmann con IC bootstrap para r y para a.
  - Varianza: Wilcoxon de rangos con signo, unilateral (r < 0), sobre las 22 unidades (R22). Estimador de Hodges–Lehmann con IC bootstrap al 95 % (10 000 remuestreos de unidades, semilla 0).
  - Accuracy: la misma estimación de Hodges–Lehmann sobre a, con su IC.
  - `analysis/compare_methods.py`.
- Minimum effect of interest: ninguno para la varianza (0019): se pre-registra solo la dirección (r < 0) y se reporta el tamaño con su IC. El margen de "igual accuracy" es δ = 0.5 pp, del orden de las diferencias entre RF y ExtraTrees en R2 y por encima del ruido entre semillas de la accuracy de una corrida en desarrollo (0.14–0.44 pp, E004; 0020).
- Decision rule: supported, refuted o inconclusive, según estas condiciones:
  - **Supported** si se cumplen las dos condiciones:
    1. el Wilcoxon de r da p < α (α según Holm, ver Multiple comparisons);
    2. el límite inferior del IC de a es > −δ.
  - **Refuted** si se cumple cualquiera de estas dos condiciones:
    1. el límite superior del IC de a es < −δ: la accuracy baja más que el margen. Es el "siempre que baja la varianza, baja la accuracy" de la pregunta;
    2. el límite inferior del IC de r es > 0: la familia tiene más varianza que RF.
  - **Inconclusive** en cualquier otro caso. Por ejemplo: la varianza baja, pero el IC de a cruza −δ; o no se detecta diferencia de varianza.
  - Se reportan siempre, sin entrar en la regla: el Hodges–Lehmann de r y de a con sus IC, y en cuántas unidades se cumple a la vez r < 0 y a > −δ.
- Competing explanation control: un control por cada explicación alternativa de 01-questions.md:
  - (a) Ventaja de ajuste: G* y R* se eligen con el mismo presupuesto y la misma regla en validación, y H1.2 compara las curvas completas.
  - (b) Árboles más chicos: se registra el tamaño de los árboles. Análisis planificado: si G* tiene árboles más chicos que R*, se repite la comparación contra RF con `min_samples_leaf` elegido en desarrollo para igualar la cantidad de hojas de G*. Si la ventaja desaparece, se reporta como explicada por el tamaño.
  - (c) Elección de datasets: la lista y la partición `dev`/apartados se fijaron antes de entrenar ningún bosque (0015). Se reporta el mismo análisis en desarrollo y en los apartados.
- Analysis code: `analysis/forest_decomposition.py` (métricas por configuración) y `analysis/compare_methods.py` (selección en desarrollo, tests y veredicto).

### H1.2 — Con el mismo error de cada árbol, la familia logra menos ρ que el mejor de RF, ExtraTrees, Dietterich y Multinomial RF
- Status: confirmatory
- Data: las mismas 22 unidades de evaluación que H1.1; los datasets de desarrollo solo para depurar y revisar las grillas.
- Conditions: todas las configuraciones de los cinco métodos (Shared setup). La familia incluye las dos escalas, que cuentan juntas en su presupuesto de 12.
- Baselines: RF (R1), ExtraTrees (R2), Dietterich (R3) y Multinomial RF (R4).
- Metric: Δρ por unidad, la diferencia de ρ̄ entre la curva de la familia y la frontera de los competidores, a igual error de cada árbol:
  1. Cada configuración da un punto (e, ρ̄), donde e es el error de Brier medio de los árboles sueltos.
  2. La curva de un método es su frontera de Pareto, unida por segmentos.
  3. La frontera de los competidores es el mínimo punto a punto de las cuatro curvas.
  4. Por unidad, Δρ es la diferencia media de ρ̄ (familia − competidores) sobre el rango de e que comparten la curva de la familia y la frontera de los competidores, integrada con la regla del trapecio sobre 200 puntos equiespaciados.
  5. Una unidad cuyo rango compartido mide menos del 10 % del rango de e de la familia queda "sin solapamiento". Se reporta y no entra en el test.
- Secondary metrics: Δρ contra cada competidor por separado (sin corrección, descriptivo); las mismas curvas con el error 0-1 de cada árbol; las curvas en el plano (error del bosque, V_M).
- Evaluation scheme: el mismo protocolo de medición que H1.1. La unidad de remuestreo es el dataset.
- Repetitions: K = 20 bosques de M = 100 árboles por configuración, con semillas comunes. ρ̄ y e se agregan dentro de la unidad antes de comparar.
- Test: Wilcoxon de rangos con signo, unilateral (Δρ < 0), sobre las unidades con solapamiento. Hodges–Lehmann con IC bootstrap al 95 % (10 000 remuestreos, semilla 0). Es una sola comparación contra la frontera de los competidores, no cuatro pares, así que no hace falta un post-hoc por rangos (R23). `analysis/compare_methods.py`.
- Minimum effect of interest: ninguno (0019): se pre-registra solo la dirección (Δρ < 0) y se reporta el tamaño con su IC.
- Decision rule: supported, refuted o inconclusive, según estas condiciones:
  - **Supported** si se cumplen las dos condiciones:
    1. el Wilcoxon da p < α (Holm);
    2. al menos 16 de las 22 unidades tienen solapamiento.
  - **Refuted** si se cumple cualquiera de estas dos condiciones:
    1. el límite inferior del IC de Δρ es > 0: la familia queda arriba de los competidores;
    2. el estimador de Hodges–Lehmann de Δρ contra ExtraTrees solo, o contra Multinomial RF solo, es ≥ 0, aunque la mejora sobre RF sea real. Es el "ExtraTrees o Multinomial RF logran lo mismo o más" de la pregunta.
  - **Inconclusive** en cualquier otro caso, incluido que menos de 16 unidades tengan solapamiento.
  - Se reportan siempre, sin entrar en la regla: el Hodges–Lehmann de Δρ con su IC y en cuántas unidades Δρ < 0.
- Competing explanation control: un control por cada explicación alternativa de 01-questions.md:
  - (a) Ventaja de ajuste: mismo presupuesto (hasta 12 configuraciones) para todos y comparación de curvas completas, no de mejores puntos.
  - (b) Árboles más chicos: se reportan las curvas con el tamaño medio de los árboles de cada punto.
  - (c) Elección de datasets: igual que H1.1.
- Analysis code: `analysis/forest_decomposition.py` y `analysis/compare_methods.py`.

### H3.1 — Con el mismo ρ, la variante de máximos locales da árboles con menos error que el sorteo plano
Pregunta secundaria; entra confirmatoria por decisión del usuario (0022).
- Status: confirmatory
- Data: las mismas 22 unidades de evaluación que H1.1 y H1.2. En desarrollo, los pilotos E006 (variante) y E007 (calibración del control) fijaron el control. En desarrollo (E008), el rango de ρ̄ del control es angosto, pero se solapa con el de la variante en más del 10 % en 12 de las 14 unidades.
- Conditions: tres métodos, todos con `GainWeightedSelector` sobre la base de la familia:
  - **variante**: la grilla de la familia con `local_maxima=True` (0021);
  - **sorteo plano**: la familia de H1.2, sin cambios;
  - **control de top-p**: el sorteo plano con `scale="max"` y (T, top_p) ∈ {(0.3, 0.65), (1, 0.4), (2, 0.35)}. Es el top-p que deja tantos candidatos como el filtro de máximos locales (E007, 0022).
- Baselines: el sorteo plano. El control de top-p responde a la explicación alternativa, no es un baseline.
- Metric: Δρ por unidad, la variante menos el sorteo plano, con la misma construcción que H1.2: frentes de Pareto en el plano (error de Brier de cada árbol, ρ̄), diferencia media sobre el rango compartido y regla del 10 % de solapamiento. Que el frente de la variante quede más abajo en ρ̄ con el mismo error equivale a que tenga menos error con el mismo ρ̄.
- Secondary metrics: Δρ de la variante contra cada competidor de H1.2 (descriptivo); la accuracy y la V_M pareadas, configuración por configuración, entre la variante y el sorteo plano; la fracción de candidatos que deja el filtro.
- Evaluation scheme: el protocolo de medición de H1.1. La unidad de remuestreo es el dataset.
- Repetitions: K = 20 bosques de M = 100 árboles por configuración, con las mismas semillas que los otros métodos.
- Test: Wilcoxon de rangos con signo, unilateral (Δρ < 0), sobre las unidades con solapamiento. Hodges–Lehmann con IC bootstrap al 95 % (10 000 remuestreos, semilla 0). `analysis/compare_methods.py`.
- Minimum effect of interest: ninguno (0019): se pre-registra solo la dirección y se reporta el tamaño con su IC. Referencia para leerlo: en desarrollo, el Hodges–Lehmann de Δρ fue −0.00024 (−0.6 % de ρ̄; E006), y el ruido de semilla de ρ̄ en una corrida es 0.001–0.005 (E004).
- Decision rule: supported, refuted o inconclusive, según estas condiciones:
  - **Supported** si se cumplen las dos condiciones:
    1. el Wilcoxon da p < 0.05;
    2. al menos 16 de las 22 unidades tienen solapamiento.
  - **Refuted** si se cumple cualquiera de estas dos condiciones:
    1. el límite inferior del IC de Δρ es > 0: la variante queda arriba del sorteo plano;
    2. el Hodges–Lehmann de Δρ de la variante contra el control de top-p, sobre el rango que comparten, es ≥ 0: un recorte equivalente logra lo mismo o más, y la variante no aporta nada propio.
  - **Inconclusive** en cualquier otro caso, incluido que menos de 16 unidades tengan solapamiento.
  - Se reportan siempre, sin entrar en la regla: el Hodges–Lehmann de Δρ con su IC, en cuántas unidades Δρ < 0, y el Hodges–Lehmann contra el control con cuántas unidades entraron.
- Competing explanation control: la explicación alternativa de 01-questions.md es que la variante sea solo un recorte más fuerte de la cola. Se controla con el top-p calibrado: deja la misma cantidad de candidatos sin elegirlos por ser máximos locales. Entra en la regla como segunda condición de Refuted.
- Analysis code: `analysis/forest_decomposition.py` y `analysis/compare_methods.py` (`test_h31`, `verdict_h31`); la calibración del control es `experiments/calibrate_top_p.py`.

## Multiple comparisons
Hay tres tests confirmatorios: los Wilcoxon de H1.1 (r), de H1.2 (Δρ) y de H3.1 (Δρ de la variante). Los de H1.1 y H1.2 responden a la misma pregunta Q1, así que forman una familia y se corrigen con Holm a α = 0.05: el p menor se compara con 0.025 y el otro con 0.05. H3.1 responde a otra pregunta (Q3) y forma su propia familia de un test, con α = 0.05 (0022). Los intervalos de confianza son al 95 % sin ajustar y se usan solo en las condiciones de las reglas que no son el test. Las comparaciones contra cada competidor por separado (secundarias de H1.2) son descriptivas y no se corrigen.

## Planned exploratory analyses
- Todo lo anterior también en los 10 datasets de desarrollo, reportado aparte (control (c)).
- RF con `min_samples_leaf` igualado en tamaño (control (b) de H1.1).
- Descomposición 0-1 de Kohavi–Wolpert (R21) para comparar con la literatura; no entra en las reglas.
- Candidatos por nodo (`tree_.n_candidates`) por dataset, contra la cantidad de umbrales de F02, para ver dónde importa Q3. Con H3.1: si el efecto de la variante crece con la cantidad de atributos de ruido (en desarrollo solo apareció en ringnorm y threenorm; E006).
- Sensibilidad: mfeat sin promediar (23 unidades); M = 500 en un subconjunto de desarrollo para controlar que ρ̄ y σ² no dependen de M.
- La idea de T creciente con la profundidad (crónica, 2026-12-02), solo si la escala `weight` sale bien.

## Deviations

### DEV01 — 2026-12-14 — The mfeat unit averages per-dataset values, not rows
- Changes: the analysis code of H1.1, H1.2 and H3.1 (`analysis/compare_methods.py`: `merge_units` replaced by `merge_values`). The design text does not change ("La unidad mfeat es el promedio de sus dos datasets").
- Why: the tagged code averaged mfeat-karhunen and mfeat-morphological row by row, by configuration label. RF's `mf` labels depend on d, so a label that existed in only one dataset (`mf=8`, karhunen only) entered the merged unit unaveraged and was chosen as R*. Each dataset is now analysed on its own (choices, fronts, Δρ), and the mfeat unit takes the mean of the two values, with NaN (no overlap) ignored when the other dataset has a value. Found by the results review (`reviews/review-2026-12-14.md`, #1).
- Seen before deciding: yes. E010–E012 (confirmatory) were computed with the tagged code; the bug was found when the review recomputed them.
- Consequence: the confirmatory verdicts stay those of the tagged code (E010 inconclusive, E011 refuted, E012 refuted). The corrected analysis (E013) is **exploratory**: H1.1 supported (p = 0.0078), H1.2 refuted, H3.1 inconclusive. Both are reported.
