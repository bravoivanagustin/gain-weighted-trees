---
doc: questions
status: active
version: "0.2"
updated: 2026-12-02
---

# Research questions

## Motivation
Los métodos basados en Random Forest ya reducen la varianza de los árboles, pero todavía se puede buscar más. Inspirados en el muestreo de los LLM (temperatura, top-k, top-p), queremos parametrizar la elección del corte de cada nodo para lograr distintos compromisos entre el error de cada árbol y la correlación entre árboles. Si la familia logra predicciones más estables que RF con la misma accuracy, y un mejor compromiso que ExtraTrees y Dietterich, ese es el aporte del paper. Si no lo logra porque los árboles empeoran demasiado, se estudia una variante que elimina cortes mediocres (Q3). Que solo le gane a RF y no a ExtraTrees cuenta como fracaso del aporte.

Nota: con la misma accuracy y menos varianza, el sesgo sube en la misma medida; el éxito de H1.1 se lee como predicciones más estables al mismo error, no como un modelo mejor. Una mejora de accuracy sería un extra.

## Q1 — ¿La familia de muestreo inspirada en los LLM (ponderación por ganancia con temperatura, top-k y top-p) logra un mejor compromiso entre el error de cada árbol y la correlación entre árboles que RF, ExtraTrees, Dietterich y Multinomial RF?
- Type: comparative
- Priority: primary
- Unit of analysis: dataset (cada método evaluado en cada dataset, con varias configuraciones de sus hiperparámetros)
- Why it matters: todos los métodos de ensamble con azar buscan bajar ρ sin empeorar cada árbol; el aporte solo es defendible si esta familia se mueve mejor en ese compromiso que los métodos existentes.
- From seed: "¿Sortear el corte con probabilidad ∝ gain^α reduce la varianza de RF?" / "¿Lo hace bajando la correlación entre árboles ρ sin subir demasiado el error de cada árbol?"
- Depends on: none

### H1.1 — Hay configuraciones de la familia con menos varianza del bosque que RF e igual accuracy
- Rationale: `max_features` mete azar por ranking sin tener en cuenta cuánto mejor es un corte que otro; ponderar por ganancia y recortar la cola de cortes mediocres (como top-k/top-p en los LLM) debería bajar ρ sin pagar tanto en error de cada árbol.
- Prediction: en la mayoría de los datasets, alguna configuración tiene menor varianza del bosque entre conjuntos de entrenamiento que RF, con accuracy equivalente.
- Refuted if: siempre que la varianza del bosque baja frente a RF, también baja la accuracy.
- Competing explanation: (a) ventaja de ajuste: la familia tiene tres perillas y RF una; (b) árboles más chicos: el sorteo cambia el tamaño o la profundidad de los árboles, y eso es lo que baja la varianza; (c) elección de datasets: funciona en los datasets elegidos y no en general.
- Discriminating evidence: (a) comparar las curvas completas que traza cada método al mover sus perillas, y los mejores puntos con el mismo presupuesto de ajuste; (b) registrar la profundidad y la cantidad de hojas, y comparar contra RF con árboles de tamaño parecido (`max_depth`, `min_samples_leaf`): si la ventaja desaparece, era el tamaño; (c) datasets elegidos antes de ver resultados con un criterio fijo, y algunos apartados para la evaluación final: si funciona en los de desarrollo y no en los apartados, era la elección.

### H1.2 — Con el mismo error de cada árbol, la familia logra menos ρ que el mejor de RF, ExtraTrees, Dietterich y Multinomial RF
- Rationale: el mismo de H1.1; además, Dietterich sortea uniforme entre los mejores (ignora cuánto mejor es cada corte, R3) y ExtraTrees sortea umbrales sin mirar la ganancia (R2), así que ponderar por ganancia debería dar más diversidad por unidad de error. Multinomial RF (R4, R6) ya pondera por ganancia, pero normaliza min-max en cada nodo y no trunca la cola; la temperatura y el top-k/top-p deberían controlar mejor el compromiso.
- Prediction: la curva error de cada árbol vs ρ de la familia queda por debajo de las de RF, ExtraTrees, Dietterich y Multinomial RF en la mayoría de los datasets.
- Refuted if: las curvas se superponen dentro del ruido en la mayoría de los datasets, o ExtraTrees o Multinomial RF logran lo mismo o más (aunque la mejora sobre RF sea real).
- Competing explanation: las mismas que H1.1 (ventaja de ajuste, árboles más chicos, elección de datasets).
- Discriminating evidence: las mismas que H1.1; la comparación por curvas completas es la principal defensa contra la ventaja de ajuste.

## Q2 — [dropped] ¿Sortear en dos etapas (primero el atributo según su ganancia, después el umbral dentro de ese atributo proporcional a la ganancia) logra un mejor compromiso que el sorteo plano?
- Type: comparative
- Priority: secondary
- Unit of analysis: dataset
- Why it matters: el sorteo plano favorece a los atributos con muchos umbrales candidatos aunque no sean mejores (`docs/open-questions.md`, pregunta 1); si Q1 falla, esta es una de las variantes para ver si el problema era ese.
- From seed: "y en caso de que no funcione muy bien, los arboles que ya sortean primero por un atributo y despues dentro de ese atributo de manera proporcional, como disminuyen la varianza?"
- Depends on: Q1 (solo se trabaja si H1.1 o H1.2 se refutan o quedan inconclusas)
- Dropped: 2026-12-02 — Multinomial RF (R4, R6) ya implementa el sorteo en dos etapas con softmax sobre la ganancia; pasa a ser un método de comparación en Q1/H1.2, no una pregunta propia.

### H2.1 — [dropped] El sorteo en dos etapas traza una mejor curva error vs ρ que el sorteo plano
- Rationale: deja de favorecer a los atributos con muchos valores distintos, que aportan muchos candidatos sin ser mejores.
- Prediction: la curva de dos etapas queda por debajo de la del sorteo plano en la mayoría de los datasets.
- Refuted if: las curvas se superponen dentro del ruido en la mayoría de los datasets.
- Competing explanation: la mejora viene de que hay menos candidatos efectivos (menos azar), no de corregir el sesgo hacia los atributos con muchos umbrales.
- Discriminating evidence: la mejora tiene que ser mayor en los datasets donde los atributos tienen cantidades de valores distintos muy desparejas; comparar además contra un sorteo plano normalizado por la cantidad de candidatos de cada atributo.

## Q3 — ¿Restringir los candidatos de cada atributo a los máximos locales de la ganancia mejora el compromiso frente al sorteo plano?
- Type: comparative
- Priority: secondary
- Unit of analysis: dataset
- Why it matters: si Q1 falla porque los árboles empeoran demasiado, la causa puede ser sortear umbrales mediocres vecinos de uno bueno; esta variante los elimina.
- From seed: "si es así la idea es sumar que de cada atributo solo se tenga en cuenta maximos locales de ganancia y estudiar la performance y varianza ahí" (2026-12-02, durante el framing)
- Depends on: Q1 (solo se trabaja si H1.1 o H1.2 se refutan o quedan inconclusas)

### H3.1 — Con el mismo ρ, la variante de máximos locales da árboles con menos error que el sorteo plano
- Rationale: los umbrales vecinos de un buen corte son casi el mismo corte repetido; sacarlos deja de gastar probabilidad en cortes mediocres.
- Prediction: con el mismo ρ, el error de cada árbol es menor que en el sorteo plano en la mayoría de los datasets.
- Refuted if: con el mismo ρ, el error de cada árbol no es menor que en el sorteo plano.
- Competing explanation: los máximos locales son solo un recorte más fuerte de la cola, equivalente a un top-k o top-p más chico.
- Discriminating evidence: comparar contra el sorteo plano con top-k o top-p ajustado para dejar la misma cantidad de candidatos; si da lo mismo, la variante no aporta nada propio.

## Terms to operationalize
- "varianza del bosque": cuánto cambian las predicciones del bosque sobre los mismos puntos de test cuando se entrena con otra muestra de los datos (varianza de la descomposición sesgo-varianza, no entre semillas con los mismos datos).
- "ρ": correlación entre las predicciones de dos árboles del mismo bosque (definición exacta pendiente: `docs/open-questions.md`, pregunta 6).
- "error de cada árbol" / "fuerza": error promedio de los árboles individuales del bosque.
- "igual accuracy" / "accuracy equivalente": diferencia con RF dentro de un margen a fijar en el diseño.
- "con el mismo error de cada árbol" / "con el mismo ρ": cómo se emparejan puntos de curvas distintas.
- "curva": puntos (error de cada árbol, ρ) que traza un método al mover sus hiperparámetros.
- "se superponen dentro del ruido": criterio de equivalencia entre curvas, a fijar en el diseño.
- "la mayoría de los datasets": proporción y conjunto de datasets, a fijar.
- "presupuesto de ajuste": cantidad de configuraciones evaluadas por método, igual para todos.
- "tamaño del árbol": profundidad y cantidad de hojas.

## Parking lot
- Q3 como modelo alternativo aunque Q1 salga bien: se retoma después de responder Q1.
- Combinar dos etapas (estilo Multinomial RF) y máximos locales: solo si Q3 lo justifica.
- Softmax sobre la ganancia cruda (`exp(gain/T)`) vs `gain^α`, y `exp(β · n · gain)`: no son preguntas de investigación sino variantes de diseño a decidir en la spec 02 (preguntas abiertas 4 y 5).
- min-p (recortar por fracción de la ganancia máxima): otra forma de truncar, como variante si top-p no alcanza.

## Deviations
