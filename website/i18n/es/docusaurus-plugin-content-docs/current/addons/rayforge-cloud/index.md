---
description: "Conecta Rayforge con los servicios alojados de Rayforge Cloud."
---

# Rayforge Cloud

Rayforge Cloud conecta Rayforge con servicios alojados. El complemento es un conector genérico: cada
servicio es independiente y aquí aparecerán más servicios a medida que estén disponibles.

## Servicios

- [Depthmap](depthmap.md): convierte una foto en un mapa de altura en escala de grises para grabar
  con potencia variable.
- [Asistente](assistant.md): responde preguntas sobre funciones, ajustes y flujos de trabajo de
  Rayforge.
- [Incidencias](issues.md): envía un informe de incidencia y, opcionalmente, un paquete de
  depuración. Previsto.
- [Privacidad](privacy.md): qué datos recibe Rayforge Cloud y cómo se utilizan.

## Configuración

Activa **Rayforge Cloud** en **Ajustes - Complementos**. No hace falta una cuenta: la primera
solicitud a un servicio configura Rayforge Cloud automáticamente y emite una clave de API gratuita.

Una clave de licencia en la [configuración de Rayforge Cloud](../../application-settings/addons.md)
reclama el nivel de pago y eleva los límites del servidor. El servidor verifica la clave y Rayforge
solo la guarda en el archivo de configuración del complemento, legible únicamente por su
propietario.

## Servidor

De forma predeterminada, el complemento usa el servidor de Rayforge Cloud en
`https://ai.barebaric.com`. Se puede configurar una instancia autoalojada con la variable de entorno
`RAYFORGE_CLOUD_URL` o editando la URL del servidor.
