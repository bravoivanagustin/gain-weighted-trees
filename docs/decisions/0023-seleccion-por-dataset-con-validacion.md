# 0023 — H1.1 elige la configuración en cada dataset, con validación en el resto del pool

- **Estado:** Aceptada (2026-12-09). Reemplaza la regla de selección en desarrollo de H1.1 (04-design.md v0.2–v0.3, [0020](0020-grilla-de-la-familia-y-delta.md) en lo que toca a esa regla).
- **Diseño:** `docs/project/04-design.md`, H1.1 y Shared setup.
- **Preguntas de investigación:** Q1, H1.1.

## Contexto

La regla anterior elegía **una** configuración de la familia y **una** de RF en los 10 datasets de desarrollo y la aplicaba a todos los apartados. En el piloto E005, la configuración elegida de la familia (`max`, T = 0.1) resultó casi igual a RF, así que H1.1 iba a salir casi seguro inconclusa: una sola T no sirve para datasets donde la mejor aleatorización es muy distinta. Los papers que proponen un método ajustan sus hiperparámetros en cada dataset con datos de entrenamiento y comparan en test. El cambio se decidió **después de ver el piloto de desarrollo y antes de mirar los apartados** (decisión del usuario, 2026-12-09); por eso queda escrito acá.

## Decisión

- **Validación.** Para cada conjunto de entrenamiento L_k, V_k son las filas del pool que no entraron en L_k: m filas que no se usan para entrenar ni son el test. En los sintéticos, V_k son m puntos nuevos generados con la semilla offset + 5000 + k, distinta de la de L_k y de la del test.
- **Elección.** En cada unidad, para RF y para la familia por igual, se elige la configuración con mejor accuracy media del bosque sobre V_k, promediada sobre los K = 20 conjuntos. Ante un empate queda la primera en el orden de la grilla. Las 12 configuraciones de cada método son su presupuesto, el mismo de antes.
- **Medición.** r y a se miden en el test con la configuración elegida en cada unidad, como antes. Las reglas de decisión de H1.1 (supported, refuted, inconclusive) y δ = 0.5 pp no cambian.
- La validación solo elige configuraciones. No entra en ninguna métrica, ni en H1.2 ni en H3.1, que comparan curvas completas.
- El runner guarda `val_acc` para todos los métodos, así la elección puede reportarse también para los competidores, de forma descriptiva.

## Por qué

- Es como se ajustan los métodos en la práctica y en la literatura. Una configuración fija para todos los datasets penaliza a un método cuya perilla depende del dataset.
- RF recibe el mismo trato: elige su `max_features` por dataset con la misma regla y el mismo presupuesto. La familia no gana por estar mejor ajustada.
- Elegir por accuracy y medir la varianza en test responde la pregunta práctica de H1.1: ajustado como lo haría un usuario, ¿el bosque de la familia varía menos que RF sin perder accuracy? Si la familia más precisa resulta ser casi RF, H1.1 sale inconclusa, y es la respuesta honesta.
- Las filas sobrantes del pool ya existen en el protocolo (0016), no tocan el test y sirven igual para todos los métodos, incluido ExtraTrees, que no usa bootstrap.

## Alternativas descartadas

- **OOB:** es el estándar de RF, pero no existe para ExtraTrees (sin bootstrap) y depende del bootstrap de cada bosque. Las filas sobrantes dan una validación igual para todos.
- **Elegir por la regla anterior (varianza mínima dentro de δ de la accuracy) en cada dataset:** V_M necesita varios conjuntos de entrenamiento y puntos fijos, y V_k cambia con k. Estimarla en validación complica el protocolo sin una ventaja clara.
- **Elegir por separado en cada L_k:** la varianza entre bosques mezclaría la de los datos con la de la elección. Una elección por unidad mantiene V_M como la varianza de una configuración fija.
- **Mantener una sola configuración para todos los datasets:** ver Contexto.
