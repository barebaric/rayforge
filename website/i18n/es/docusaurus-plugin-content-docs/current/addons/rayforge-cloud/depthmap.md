---
description:
  "Convierte una foto en un mapa de profundidad en escala de grises para grabar con potencia
  variable."
---

# Depthmap

El servicio Depthmap convierte una fotografía en un mapa de altura en escala de grises que se puede
grabar con potencia láser variable. Las zonas claras y oscuras del resultado controlan la
profundidad del grabado en el material.

![El diálogo Generar mapa de profundidad](/screenshots/addon-cloud-depthmap.webp)

## Antes de empezar

- Activa **Rayforge Cloud** en **Ajustes - Complementos**.
- Importa la foto que quieres convertir.
- Selecciona exactamente una pieza en el lienzo.

No hay que configurar una clave de API por separado: la primera conversión emite una clave gratuita
automáticamente.

## Convertir una foto

1. Selecciona la pieza de imagen en el lienzo.
2. Abre **Herramientas - Generar mapa de profundidad...**
3. Ajusta la configuración de conversión a la derecha.
4. Pulsa **Vista previa** para ejecutar la conversión y revisar el resultado.
5. Pulsa **Añadir al documento** para conservar el resultado.

Las ediciones de imagen existentes, como Invertir o Ajustar, se aplican a la fuente antes de
enviarla al servicio. La nueva pieza conserva el tamaño físico de la fuente y se coloca a su lado en
un solo paso de deshacer.

## Ajustes

- **Realzar relieve** resalta los detalles de la superficie. Desactívalo para conservar el rango de
  profundidad propio del modelo, que es más plano pero estrictamente fiel.
- **Invertir** hace que las zonas claras sean los cortes más profundos.
- **Intensidad del realce** controla cuánto se eleva el relieve. Los valores altos también elevan
  más el ruido.
- **Resolución** es el número de píxeles con el que trabaja el modelo. Los valores altos conservan
  más detalle y tardan más.

## Límites y licencia

El diálogo muestra cuántas conversiones quedan hoy. El nivel gratuito es limitado; una clave de
licencia en la
[configuración del proveedor Rayforge Cloud](../../application-settings/ai-provider.md) reclama el
nivel de pago y eleva el límite. Un arranque en frío puede tardar porque el servidor carga el modelo
de profundidad la primera vez.
