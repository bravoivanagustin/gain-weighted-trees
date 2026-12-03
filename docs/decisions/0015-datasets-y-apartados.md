# 0015 — Datasets: OpenML-CC18 numéricos, con un tercio para desarrollo y dos tercios apartados

- **Estado:** Aceptada (2026-12-03).
- **Documento:** `docs/project/03-data.md` (lista, hallazgos, cómo regenerarla).

## Contexto

Q1 se responde por dataset, y H1.1 pide que los datasets se elijan antes de ver resultados con un criterio fijo, apartando algunos para la evaluación final ("si funciona en los de desarrollo y no en los apartados, era la elección"). Además, el mecanismo (sesgo, varianza y ρ entre conjuntos de entrenamiento) necesita datasets grandes, de donde se puedan sacar muchos conjuntos de entrenamiento, o generadores sintéticos.

## Decisión

1. **Universo:** las 72 tareas de OpenML-CC18 (estudio 99, R18). Su curaduría ya descartó datasets triviales, artificiales o sin fuente, con criterios de ellos y no nuestros.
2. **Filtros, solo con metadatos:**
   - todos los atributos numéricos (la única columna nominal es la clase);
   - sin datos faltantes;
   - d/n < 1/10 con n truncado a 5000 (criterio de R19);
   - fuera los problemas documentados: los errores que reconoce R18 (balance-scale es artificial, mnist_784 se agrupa por escritor), los de objetivo determinista (jungle_chess, criterio de R19) y los que no son i.i.d. según su descripción (ozone-level-8hr, wall-robot-navigation, GesturePhaseSegmentation).

   Quedan 29, con multiclase incluida.
3. **Dos protocolos:**
   - **B, validación cruzada:** todos los datasets, truncados a 5000 filas con un submuestreo estratificado fijo.
   - **A, mecanismo:** los que tienen al menos 5000 filas (8) más los generadores de R20 (twonorm, threenorm, ringnorm, waveform).
4. **Unidad de partición: el dataset.** Por sorteo con semilla 20261203, estratificado por grupo, un tercio va a desarrollo (10) y dos tercios quedan apartados (19).
   - Los de desarrollo se usan para armar y depurar el protocolo y para fijar rangos de hiperparámetros.
   - Los apartados no se cargan hasta las corridas confirmatorias, salvo para verificar el hash.
   - Los generadores sintéticos no se reparten: desarrollo y evaluación usan rangos de semillas disjuntos, que se fijan en el diseño.
5. **Los datasets se usan como los distribuye OpenML**, sin quitar duplicados (03-data F01).

## Por qué

- Los atributos categóricos cambian el conjunto de cortes candidatos según cómo se codifiquen, y eso confunde justo a un método que pondera por ganancia. Geurts et al. (R2) usaron el mismo criterio.
- Una suite curada por otros y filtrada con reglas escritas antes de mirar deja poco margen para elegir datasets a favor del método.
- Apartar datasets enteros, y no solo filas, es lo que pide H1.1(c): la afirmación es sobre datasets nuevos.
- Cinco mil filas acotan el costo de un árbol de NumPy puro (~0.2–0.3 s con `max_features="sqrt"`, medido el 2026-12-03) sin bajar de los tamaños habituales en la literatura.
- Con 19 apartados quedan más de 10 datasets para los tests entre datasets.

## Alternativas descartadas

- **La lista de Geurts et al. (R2):** son datasets de UCI de 2006 elegidos a mano, y algunos tienen atributos categóricos.
- **Toda CC18 con one-hot:** cambia los candidatos de cada nodo según la codificación (ver arriba).
- **Filtro "no demasiado fácil" de R19:** se aplica mirando el score de modelos, o sea, eligiendo datasets por sus resultados. CC18 ya descarta los que un árbol resuelve al 100 %.
- **Quitar duplicados:** aleja los datos de los que usa la literatura y afecta a todos los métodos por igual. Se reporta como hallazgo y el diseño decide cómo tratarlos en el protocolo A.
- **Solo clasificación binaria:** dejaría afuera la mitad de la lista, y el Gini y los selectores no dependen de la cantidad de clases.
- **No apartar datasets:** H1.1(c) lo pide.
