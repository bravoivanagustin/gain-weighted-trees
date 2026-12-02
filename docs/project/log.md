# Log

## 2026-12-02 NOTE (project-kickoff)
Proyecto adoptado en la suite de investigación con la fase 1 (árbol CART verificado contra sklearn) ya terminada. Brief v0.1 armado a partir del material existente y una entrevista. Las corridas de equivalencia y los benchmarks de la fase 1 son controles de corrección del software, no experimentos, y no se registran acá. Excepciones locales a CONVENTIONS.md en `CLAUDE.md`.

## 2026-12-02 NOTE (research-framing)
Preguntas v0.1 activas. Q1 (principal, comparativa): si la familia de muestreo inspirada en los LLM (ponderación por ganancia con temperatura, top-k y top-p) logra un mejor compromiso error de cada árbol vs ρ que RF, ExtraTrees y Dietterich; H1.1 (menos varianza que RF con igual accuracy) y H1.2 (mejor curva que los tres). Q2 (dos etapas) y Q3 (máximos locales) secundarias, condicionadas a que Q1 salga mal. Sin congelar: se propone congelar después de literature-scout y antes de mirar resultados de bosques.
