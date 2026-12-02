# Log

## 2026-12-02 NOTE (project-kickoff)
Proyecto adoptado en la suite de investigación con la fase 1 (árbol CART verificado contra sklearn) ya terminada. Brief v0.1 armado a partir del material existente y una entrevista. Las corridas de equivalencia y los benchmarks de la fase 1 son controles de corrección del software, no experimentos, y no se registran acá. Excepciones locales a CONVENTIONS.md en `CLAUDE.md`.

## 2026-12-02 NOTE (research-framing)
Preguntas v0.1 activas. Q1 (principal, comparativa): si la familia de muestreo inspirada en los LLM (ponderación por ganancia con temperatura, top-k y top-p) logra un mejor compromiso error de cada árbol vs ρ que RF, ExtraTrees y Dietterich; H1.1 (menos varianza que RF con igual accuracy) y H1.2 (mejor curva que los tres). Q2 (dos etapas) y Q3 (máximos locales) secundarias, condicionadas a que Q1 salga mal. Sin congelar: se propone congelar después de literature-scout y antes de mirar resultados de bosques.

## 2026-12-02 NOTE (literature-scout)
Literatura v0.1 activa: 17 referencias (16 activas, 1 duplicada), 2 rondas (búsqueda en OpenAlex y citas). Hallazgo principal: el muestreo de cortes según la ganancia ya existe (Ali 1995, R7; Multinomial RF, R4/R6; mecanismo exponencial, R11; GRASP, R9/R10) y Dietterich (R3) lo propuso como "an obvious next step"; nadie mide ρ, fuerza ni varianza para esa familia, ni usa temperatura sobre la ganancia cruda o top-k/top-p. Sugerencias para research-framing en la síntesis (Q2 ya implementada por R4/R6; agregar Multinomial RF a H1.2). Textos pendientes de conseguir: R7, R9, R10, R12, R14.

## 2026-12-02 NOTE (research-framing)
Preguntas v0.2: Q2 (sorteo en dos etapas) descartada porque Multinomial RF (R4, R6) ya la implementa; Multinomial RF pasa a ser método de comparación en Q1 y H1.2. Referencias de 02-literature.md reasignadas.

## 2026-12-02 NOTE (research-framing)
Preguntas congeladas en v1.0 por decisión del usuario, después de literature-scout y antes de entrenar ningún bosque. Desde ahora los cambios van a `## Deviations` de `01-questions.md`. Activas: Q1 (H1.1, H1.2) principal y Q3 (H3.1) secundaria; Q2 descartada.

## 2026-12-02 NOTE (diseño de la fase 2)
Variantes declaradas antes de ver resultados de bosques (`docs/decisions/0008`–`0011`, spec `.claude/specs/02-gain-weighted-selector.md`): familia principal softmax sobre `g/g_max` con temperatura, top-k y top-p; variante secundaria con `W_t/W_raíz · g`, que se reporta siempre y cuenta en el presupuesto de ajuste; normalización por la impureza del padre solo exploratoria; corrección por cantidad de umbrales solo como último recurso si Q1 y Q3 salen mal (exploratoria, como desvío). Selectores de comparación: Dietterich top-k (k = 20) y Multinomial RF. El rango de T no está calibrado: se fija con un piloto exploratorio de árboles sueltos después del M1 de la fase 2, sin mirar error ni ρ.
