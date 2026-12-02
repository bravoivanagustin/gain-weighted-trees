# 0009 — Sorteo plano sobre todos los cortes, sin corregir por la cantidad de umbrales

- **Estado:** Aceptada (2026-12-02). Resuelve la pregunta 1 de `docs/open-questions.md`.
- **Spec:** `.claude/specs/02-gain-weighted-selector.md` (a escribir)
- **Preguntas de investigación:** Q1, Q3 (`docs/project/01-questions.md` v1.0)

## Contexto

Con el softmax de [0008](0008-softmax-normalizado-por-el-maximo.md) sobre todos los cortes del nodo, un atributo continuo aporta muchos umbrales vecinos casi igual de buenos y entre todos se llevan mucha probabilidad, mientras que un atributo binario aporta un solo corte. Top-k y top-p lo atenúan con T baja, pero no lo eliminan.

## Decisión

- La familia de Q1 sortea **plano** sobre todos los cortes candidatos del nodo, sin corregir por la cantidad de umbrales de cada atributo.
- Diagnóstico obligatorio: en cada corte elegido se registra el atributo y cuántos umbrales candidatos tenía en ese nodo, para medir el efecto en vez de suponerlo.
- Si Q1 sale mal, dos métodos que ya están en el plan dicen si la causa era esta: Multinomial RF (sortea primero el atributo) y Q3 (solo máximos locales, elimina a los vecinos).
- **Último recurso:** una variante que divide la probabilidad de cada corte por la cantidad de umbrales de su atributo. No se implementa ni se corre salvo que Q1 y Q3 salgan mal, y en ese caso es exploratoria y va como desvío.

## Por qué

- Q1 pregunta por el sorteo plano tal cual; corregirlo de entrada cambiaría la pregunta congelada.
- Una variante corregida suma una perilla a la familia, que pesa en contra en la comparación con igual presupuesto de ajuste (explicación alternativa (a) de H1.1).
- Las dos explicaciones de un posible fracaso ya tienen su método en el plan, y el diagnóstico permite ver el sesgo sin agregar variantes.

## Alternativas descartadas

- **Dos etapas como variante propia:** es Multinomial RF, que ya es método de comparación (Q2 descartada).
- **Corregir por la cantidad de umbrales desde el principio:** ver "Por qué"; queda como último recurso.
