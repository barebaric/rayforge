---
description: "Qué datos recibe Rayforge Cloud y cómo se utilizan."
---

# Política de privacidad

Rayforge Cloud es operado para el proyecto Rayforge por Samuel Abels.

## Qué datos recibe Rayforge Cloud

### Asistente

Cuando haces una pregunta al asistente, Rayforge envía:

- tu mensaje y los mensajes recientes de la conversación actual
- la versión de Rayforge
- la configuración de la aplicación y el perfil de la máquina actual
- los últimos 100 mensajes del registro

Rayforge elimina las claves de API, claves de licencia, contraseñas, tokens y secretos similares
conocidos antes de enviar una solicitud. La eliminación no puede garantizar que se encuentre cada
valor sensible. El registro y la configuración aún pueden contener nombres de archivo, detalles del
dispositivo u otra información sobre tu instalación. No incluyas información personal o confidencial
en un mensaje.

El asistente no recibe tu proyecto actual ni el contenido de tu diseño. El servidor no conserva un
historial de conversaciones; utiliza los mensajes de cada solicitud para producir la respuesta y
solo registra el número de solicitudes para tu límite diario.

El servidor también puede registrar información derivada de una solicitud, como si la pregunta
reveló un error o una laguna en la documentación. Esa información derivada puede conservarse aunque
el mensaje original no se guarde.

### Mapa de profundidad

Cuando generas un mapa de profundidad, Rayforge envía la imagen seleccionada al servidor. El
servidor devuelve el mapa de altura generado y registra la solicitud para tu límite diario.

### Informes de errores

Cuando informas de un error, Rayforge envía la descripción que escribes, una dirección de correo
electrónico opcional, la versión de Rayforge y el volcado de depuración que se muestra en el
diálogo. El volcado de depuración contiene la configuración de la aplicación, los perfiles de las
máquinas, la información del sistema y de las dependencias, el registro de la sesión actual y los
datos de identificación de dispositivos. Por defecto no contiene el proyecto actual; si activas
**Incluir proyecto actual**, se añade el archivo del proyecto al volcado.

El archivo de depuración se almacena en el servidor de Rayforge Cloud y se enlaza desde la
incidencia.

Los informes de errores se publican como incidencias de GitHub en el
[repositorio de Rayforge](https://github.com/rayforge-org/rayforge/issues), por lo que todo lo que
incluyas en la descripción o en el volcado de depuración se hace público.

## Cómo se utilizan los datos

Los datos se utilizan para responder a tu pregunta, generar la imagen solicitada, crear el informe
que has pedido, aplicar los límites de uso y diagnosticar problemas. Los mensajes del asistente y
los informes de errores pueden analizarse, incluso con herramientas de IA, para mejorar futuras
versiones de Rayforge.

## Proveedores de servicios

El servicio público Rayforge Cloud se ejecuta en infraestructura operada para el proyecto Rayforge.
GitHub almacena los informes de errores y los publica públicamente. Rayforge Cloud no vende datos
personales ni los utiliza para publicidad.

## Tus opciones

Puedes dejar de utilizar los servicios en cualquier momento y desactivar el complemento en
**Ajustes - Complementos**. Un complemento desactivado deja de enviar solicitudes. Puedes solicitar
la eliminación de un informe de error a través del
[repositorio de Rayforge](https://github.com/rayforge-org/rayforge/issues).

## Cambios

Esta política puede actualizarse cuando cambien los servicios. La versión actual se publica siempre
en esta página.

Esta traducción es solo informativa; la versión inglesa es la autorizada.
