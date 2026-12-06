# 0022 — H3.1 entra confirmatoria, con un control de top-p calibrado

- **Estado:** Aceptada (2026-12-06).
- **Diseño:** `docs/project/04-design.md`, H3.1.
- **Preguntas de investigación:** Q3, H3.1 (`docs/project/01-questions.md` v1.0). Variante: [0021](0021-maximos-locales.md).

## Contexto

El piloto E006 comparó la variante de máximos locales con el sorteo plano en los 14 datasets de desarrollo. En los reales, el frente apenas se mueve (Hodges–Lehmann de Δρ = −0.6 %, dentro del ruido de semilla de E004). En ringnorm y threenorm baja 10–13 %. Lo más probable es que H3.1 salga inconclusa en los apartados. Igual el usuario decidió dejarla confirmatoria (2026-12-06): sale barata, porque se agregan 15 configuraciones por dataset a una corrida que se hace igual, y un resultado nulo escrito antes de mirar los apartados también es un resultado.

01-questions.md pide un control para la explicación alternativa: la variante sería solo un recorte más fuerte de la cola, equivalente a un top-p más chico. La evidencia que discrimina es comparar contra el sorteo plano con un top-p que deje la misma cantidad de candidatos.

## Decisión

- **Métrica.** Es la misma Δρ de H1.2: la diferencia media de ρ̄ entre el frente de Pareto de la variante y el del sorteo plano, con el mismo error de árbol. Que un frente quede más abajo en ρ̄ con el mismo error equivale a que tenga menos error con el mismo ρ̄, que es lo que dice H3.1. Usar Δρ permite reusar el código y las reglas de solapamiento de H1.2.
- **Control.** Es el sorteo plano con `scale="max"` y un top-p fijo por temperatura: (T, top_p) = (0.3, 0.65), (1, 0.4) y (2, 0.35). Los valores salen de E007, que solo mira candidatos y ganancias. En cada nodo del bosque con máximos locales, E007 midió qué masa del sorteo plano juntan sus n candidatos más probables, siendo n la cantidad que deja el filtro. Esa masa es el top-p que deja n candidatos. Se tomó la mediana sobre nodos, después la mediana sobre los 14 datasets de desarrollo, y se redondeó.
  - El control usa solo T ≥ 0.3, por la misma razón que en 0020: con T baja, top-p no cambia el sorteo.
  - Los valores son iguales en todos los datasets, como el resto de las grillas.
- **Regla.** Tiene la misma estructura que H1.2: se pre-registra solo la dirección, sin efecto mínimo (0019). El control puede refutar: si el frente del control queda igual o más abajo que el de la variante (Hodges–Lehmann de Δρ variante − control ≥ 0, sobre el rango que comparten), la variante no aporta nada propio.
- **Comparaciones múltiples.** H3.1 responde a otra pregunta (Q3), así que forma su propia familia de un test, con α = 0.05, sin entrar en el Holm de Q1.

## Por qué

- Un top-p fijo por T calibrado con la cantidad de candidatos es lo que pide la evidencia discriminante de 01-questions.md, sin usar top-k (decisión del usuario, 0021).
- Calibrar con candidatos y no con error o ρ̄ evita elegir el control mirando el resultado que tiene que discriminar.
- En E007, el top-p equivalente varía poco entre datasets (por ejemplo, con T = 1, de 0.30 a 0.51), así que un valor fijo es un emparejamiento razonable.

## Alternativas descartadas

- **Top-p adaptativo por nodo**, igual a la masa exacta de los máximos locales de ese nodo: deja la misma cantidad de candidatos nodo por nodo, pero ya no es un miembro de la familia sino una variante nueva que depende del filtro que quiere controlar.
- **Top-k igualado** a la cantidad de máximos locales: el usuario dejó top-k fuera (0021).
- **Unir el control con el sorteo plano en un solo frente:** el control cubre solo la zona de T alta, así que una ventaja de la variante en otra zona tapaba el resultado del control (lo mostró el dry run).
- **Dejar H3.1 exploratoria:** se pierde la única ocasión de evaluarla en los apartados sin haberlos mirado.
