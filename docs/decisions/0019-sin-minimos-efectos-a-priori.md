# 0019 — Reglas de decisión sin mínimos efectos fijados de antemano

- **Estado:** Aceptada (2026-12-04, propuesta charlada con el usuario el 2026-12-03).
- **Diseño:** `docs/project/04-design.md`, reglas de H1.1 y H1.2.

## Contexto

La primera versión del diseño (0.1) pedía, para dar por sostenidas H1.1 y H1.2, efectos mínimos fijados de antemano: 10 % menos de varianza del bosque, Δρ ≤ −0.02 y ganar en más de la mitad de las unidades. Esos números no salían de ninguna medición: eran órdenes de magnitud razonables, con la promesa de revisarlos con el ruido del piloto.

El usuario no los ve necesarios: la idea es entender cómo funciona el método y, en todo caso, después ver qué sirve dentro de los resultados.

## Decisión

- Se pre-registra solo la **dirección** de cada hipótesis (r < 0 en H1.1, Δρ < 0 en H1.2), con el Wilcoxon unilateral y Holm como antes.
- El tamaño se reporta siempre con su estimador de Hodges–Lehmann y su IC bootstrap, sin umbral.
- Sin mínimo, la refutación pasa a ser que el IC excluya el 0 en la dirección contraria (la familia peor). "Sin diferencia detectable" queda inconcluso.
- **δ = 0.5 pp se mantiene** como definición de "igual accuracy": en la regla de selección de H1.1 y en su condición de accuracy (no inferioridad). No es un mínimo efecto del método sino lo que la pregunta llama "igual accuracy"; sin un margen, H1.1 no tendría cómo fallar por accuracy. Se revisa con el ruido entre semillas del piloto, antes de congelar.
- Se mantienen las condiciones que no son de tamaño: al menos 16 unidades con solapamiento en H1.2 y la refutación por ExtraTrees o Multinomial RF solos.

## Por qué

- Un umbral sin anclaje medido no protege contra nada: si el piloto lo moviera, el número final saldría de mirar datos de desarrollo de todas formas.
- La dirección pre-registrada sigue impidiendo leer a favor un resultado en contra, que es lo que más importa del pre-registro.
- La contracara, aceptada: con 22 unidades, un efecto real pero chico puede dar "supported". Por eso el tamaño con su IC va siempre al lado del veredicto.

## Alternativas descartadas

- **Mantener los mínimos y calibrarlos con el piloto:** fija un número que el usuario no considera significativo para la pregunta.
- **Sacar también δ:** H1.1 dice "igual accuracy"; sin un margen, cualquier pérdida de accuracy significativa, por mínima que fuera, la refutaría.
