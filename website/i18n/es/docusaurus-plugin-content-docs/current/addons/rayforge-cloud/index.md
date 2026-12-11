---
description: "Conecta Rayforge con los servicios alojados de Rayforge Cloud."
---

# Rayforge Cloud

Rayforge Cloud conecta Rayforge con servicios alojados. El complemento es un conector genérico: cada
servicio es independiente y aquí aparecerán más servicios a medida que estén disponibles.

## Servicios

- [Depthmap](depthmap.md): convierte una foto en un mapa de altura en escala de grises para grabar
  con potencia variable.
- [Asistente](assistant.md): responde preguntas sobre Rayforge basadas en el código fuente y la
  documentación. Previsto.
- [Incidencias](issues.md): envía un informe de incidencia y, opcionalmente, un paquete de
  depuración. Previsto.

## Configuración

Activa **Rayforge Cloud** en **Ajustes - Complementos**. No hace falta una cuenta: la primera
solicitud a un servicio crea automáticamente un proveedor de Rayforge Cloud y emite una clave de API
gratuita.

Una clave de licencia en la
[configuración del proveedor Rayforge Cloud](../../application-settings/ai-provider.md) reclama el
nivel de pago y eleva los límites del servidor. El servidor verifica la clave y Rayforge solo la
guarda en el archivo de configuración del complemento, legible únicamente por su propietario.

## Servidor

De forma predeterminada, el complemento usa el servidor de Rayforge Cloud en
`https://ai.barebaric.com`. Se puede configurar una instancia autoalojada con la variable de entorno
`RAYFORGE_CLOUD_URL` o editando la URL base del proveedor.
