---
doc: brief
status: active
version: "0.1"
updated: 2026-12-02
project_type: research
docs_language: es
---

# gain-weighted-trees

> Borrador armado el 2026-12-02 a partir de material existente (`CLAUDE.md`, `README.md`, `.claude/specs/`, `.claude/STATUS.md`, `docs/decisions/`, `docs/open-questions.md` y el historial de git), completado con una entrevista corta. Revisar lo marcado *(del material existente)*.

## Objective
Reducir la varianza de Random Forest cambiando cómo cada árbol elige sus cortes: en lugar de tomar siempre el de mayor ganancia, sortear el corte con probabilidad ponderada por su ganancia (por ejemplo `p ∝ gain^α`). Importa porque `max_features` agrega azar por ranking sin tener en cuenta *cuánto* mejor es un corte que otro, y la varianza del ensamble depende de la correlación entre árboles (`ρσ² + (1−ρ)σ²/B`). *(del material existente)*

## Context
Proyecto personal que viene de una idea propia, iniciado el 2026-11-15. La fase 1 está terminada (2026-12-01): un árbol CART propio en numpy con selector de cortes intercambiable, verificado nodo por nodo contra `sklearn.tree.DecisionTreeClassifier` 1.8. Siguen las fases 2 (`GainWeightedSelector`), 3 (bosque propio) y 4 (experimentos), según `.claude/specs/00-roadmap.md`. *(del material existente)*

## Deliverable
Un paper.

## Constraints
- Deadline: sin fecha.
- Compute / budget: por ahora la VM de desarrollo (aarch64, 2 núcleos). Si los experimentos son muy pesados, hay otra máquina posible, a confirmar. Referencia medida: ~0.5 s por árbol con `max_features="sqrt"` en 10 000×20, ~50 s por bosque de 100 árboles (`docs/decisions/0007`).
- Data access: datasets públicos de clasificación (sklearn y repositorios públicos); la selección está pendiente. *(del material existente)*
- People: solo yo; decido yo.

## Scope
### In scope
- Selector ponderado por ganancia, plano y en dos etapas (primero el atributo, después el umbral). *(del material existente)*
- Bosque propio con bootstrap como pesos, `max_features` y selector. *(del material existente)*
- Comparación contra Random Forest, Extremely Randomized Trees y la selección aleatoria entre los mejores cortes de Dietterich (2000), midiendo el mecanismo (error de cada árbol, correlación entre árboles, varianza entre bosques) y no solo la accuracy. *(del material existente)*

### Non-goals
- Regresión: solo clasificación con Gini.
- Competir en velocidad con sklearn o reemplazarlo como librería.
- Estado del arte en accuracy: no se busca ganarle a boosting ni a otros modelos fuertes, sino entender el efecto sobre la varianza y `ρ` frente a RF, ExtraTrees y Dietterich.

## Seed questions
- ¿Sortear el corte con probabilidad ∝ gain^α reduce la varianza de RF? *(del material existente)*
- ¿Lo hace bajando la correlación entre árboles `ρ` sin subir demasiado el error de cada árbol? *(del material existente)*
- "Y en caso de que no funcione muy bien, los árboles que ya sortean primero por un atributo y después dentro de ese atributo de manera proporcional, ¿cómo disminuyen la varianza?"

## Open uncertainties
- No sabemos todavía si hay trabajo previo que ya muestree cortes según su ganancia (falta la búsqueda bibliográfica).
- Qué significa exactamente "α → ∞": el desempate de la fase 1 no es el límite del sorteo plano, y eso puede mover el control "α → ∞ reproduce RF" (`docs/open-questions.md`, pregunta 5).
- Cómo medir `ρ`: hay varias definiciones no equivalentes (pregunta 6).
- Si el cómputo alcanza para la grilla de α × métodos × datasets × repeticiones (pregunta 7).
- Cómo separar los datos de desarrollo (elegir α) de los de evaluación final cuando se usa validación cruzada repetida (por ejemplo, apartando datasets enteros): se decide en data-audit.
