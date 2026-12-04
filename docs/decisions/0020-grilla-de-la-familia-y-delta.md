# 0020 — Grilla de T de la familia desde los pilotos de desarrollo; δ = 0.5 pp confirmado

- **Estado:** Aceptada (2026-12-04, aprobada por el usuario).
- **Diseño:** `docs/project/04-design.md`, Shared setup (grilla de la familia) y regla de H1.1 (δ). Resuelve el "se revisa antes de congelar" de 0019.

## Contexto

La grilla de la familia del diseño 0.1 salía del piloto E001, que solo midió árboles sueltos (candidatos efectivos, profundidad), no error ni ρ. El diseño preveía cambiar las grillas en desarrollo, antes de congelar, si no cubrían las curvas.

- **E002** (5 unidades de desarrollo, todos los métodos): con T ≤ 0.1 (`max`) y T ≤ 0.001 (`weight`), la familia es casi igual a RF ⌈√d⌉; solo T = 0.1 baja ρ̄ (3–22 %). No llega a la zona de ρ̄ de ExtraTrees, Dietterich y Multinomial RF.
- **E003** (mismas unidades, solo la familia): con T de 0.2 a 2 (`max`) y de 0.003 a 0.03 (`weight`), la familia recorre el rango de ρ̄ de los competidores. Pasado T = 1 casi no cambia más.
- **E004** (réplica de E002 + E003 en L_20 … L_39): el desvío de una corrida es de 0.14–0.44 pp en la accuracy del bosque, 2–11 % en V_M y 3–16 % en ρ̄.

## Decisión

- **Grilla de la familia** (12 configuraciones, como cada competidor):
  - `scale="max"`: T ∈ {0.03, 0.1, 0.3, 0.5, 1, 2}, sin top-p;
  - `scale="max"` con `top_p = 0.9`: T ∈ {0.3, 1};
  - `scale="weight"`: T ∈ {0.001, 0.003, 0.01, 0.03}.
- Se mantienen las dos escalas (0008). El usuario decidió no sacar `weight`.
- **δ = 0.5 pp** queda fijo, en la regla de selección de H1.1 y en su veredicto (no inferioridad de la accuracy).

## Por qué

- La grilla es el rango donde la perilla hace algo, visto en desarrollo; no se eligieron valores por cómo le iba a la familia contra los competidores, sino para que su curva cubra el mismo rango de ρ̄. Es lo que el diseño preveía hacer antes de congelar.
- T = 0.03 y 0.1 quedan para cubrir el tramo cercano a RF; T = 2 marca el extremo casi uniforme.
- Top-p con T baja no cambia nada (en E002 sus puntos caían sobre los de `top_p = None`); con T ≥ 0.3 la distribución es más pareja y truncar el 10 % de cola puede moverla. Top-p es una de las perillas de Q1, así que queda en la grilla.
- δ = 0.5 pp está por encima del ruido de una corrida en la accuracy (0.14–0.44 pp): un margen menor confundiría ruido con pérdida. Sin δ en el veredicto, H1.1 no probaría la parte de "igual accuracy".

## Alternativas descartadas

- **Mantener la grilla de E001:** la familia quedaría casi idéntica a RF y H1.2 no podría compararse en el rango de los competidores.
- **Usar solo `max` con 12 valores de T:** propuesta y rechazada por el usuario; `weight` tiene sentido como variante.
- **Más de 12 configuraciones para la familia:** rompe la igualdad del presupuesto de ajuste (explicación alternativa (a) de H1.1).
- **Sacar δ del veredicto y reportar la accuracy aparte:** H1.1 dejaría de poner a prueba "igual accuracy".
