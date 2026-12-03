# 0018 — Controles del bosque contra sklearn: margen corregido por la cantidad de comparaciones

- **Estado:** Aceptada (2026-12-03). Extiende [0006](0006-criterio-capa-3.md) a los controles del bosque; para la capa 3 del árbol, 0006 no cambia.
- **Spec:** `.claude/specs/03-forest.md` §5.3

## Contexto

La spec 03 aplicó el criterio de 0006 (|media de las diferencias pareadas| ≤ 3 errores estándar) a cada comparación del control "T = 0 reproduce RF". 0006 lo calibró para 3 comparaciones, con ~1 % de chance de alguna falsa alarma. El control del bosque tiene muchas más: 16 combinaciones × 5 métricas en predicción y 2 × 4 en el mecanismo, o sea 88. Además, con S = 10 semillas el margen es una t con 9 grados de libertad y falla ~1.5 % de las veces por comparación, no 0.3 %. Con 88 comparaciones y S = 30, la chance de que alguna falle por azar es ~38 %.

Pasó dos veces, siempre en el Brier medio de los árboles:

- mecanismo, breast_cancer, S = 10: diferencia 0.00125, margen 0.00114;
- predicción, wine, `max_features=None`, `min_samples_leaf=1`, S = 30: diferencia 0.0056, margen 0.0054 (t ≈ 3.15).

Las dos se investigaron antes de leerlas como azar:

- el mecanismo en breast_cancer con 30 semillas nuevas (10–39): diferencia 0.0007, t = 1.8; ρ̄, σ² y V_M con t < 1;
- la predicción en breast_cancer, con otras 30 particiones y M = 100: pasó en las 4 combinaciones;
- **árbol por árbol con los mismos pesos de bootstrap** y `max_features=None`, donde lo único que puede diferir es el desempate entre cortes con igual ganancia: 4000 pares de árboles por dataset (200 particiones × 20 árboles). En breast_cancer, diferencia de Brier −0.00015 (t = −0.34); en wine, +0.0014 (t = 1.35), con 2786 de 4000 árboles distintos de los de sklearn por empates. Estas t cuentan cada árbol como independiente, lo que las agranda (los 20 árboles de una partición comparten datos), así que la evidencia de una diferencia es todavía menor.

## Decisión

- Cada comparación del §5.3 usa S = 30 y el margen `t_{1 − α/(2m), S−1}` errores estándar, con α = 0.01 para el conjunto y m = la cantidad total de comparaciones (Bonferroni). Con m = 92, son ~4.6 errores estándar. Así la chance de alguna falsa alarma vuelve a ser ~1 %, como en 0006.
- Se agrega al §5.3 el control **árbol por árbol con los mismos pesos** (breast_cancer y wine, 200 particiones × 20 árboles, `max_features=None`; Brier en test y cantidad de hojas). La unidad es la partición: se promedian sus 20 árboles y el test va sobre las 200 medias. Aísla el único punto en que los árboles pueden diferir y tiene más potencia que comparar bosques, porque cada partición aporta 20 pares con los mismos pesos.

## Por qué

- Un margen por comparación, con decenas de comparaciones, convierte el control en una alarma que suena por azar en un tercio de las corridas. Eso enseña a ignorar las fallas, que es peor que un margen más ancho.
- El margen más ancho pierde potencia en cada comparación de bosques. La compensa en parte el control árbol por árbol, que aísla el desempate con 200 particiones en lugar de 30 y sin el ruido del muestreo de atributos.

## Alternativas descartadas

- **Cambiar las semillas hasta que pase:** prohibido (0006).
- **Dejar 3 errores estándar y aceptar las fallas a mano:** cada corrida pediría una investigación; con ~38 % de falsas alarmas, se terminaría por no mirar.
- **Menos métricas:** las métricas de los árboles (Brier, profundidad, hojas) son las que más se acercan al mecanismo; sacarlas debilita el control donde importa.
- **Holm en lugar de Bonferroni:** da casi lo mismo con una sola falla posible y es menos legible en un test unitario.
