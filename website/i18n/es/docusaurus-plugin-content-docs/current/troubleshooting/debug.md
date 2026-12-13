# Solución de Problemas y Reporte de Issues

Si estás experimentando problemas con Rayforge, especialmente con conectar o controlar tu máquina,
estamos aquí para ayudarte. La mejor manera de obtener soporte es proporcionando un reporte de
depuración detallado. Rayforge tiene una herramienta integrada que facilita esto.

## Cómo Crear un Reporte de Depuración

Sigue estos simples pasos para generar y compartir un reporte:

#### 1. Guardar el Reporte

Ve a **Ayuda → Guardar Registro de Depuración** en la barra de menú. Esto empaquetará toda la
información de diagnóstico necesaria en un solo archivo `.zip`. Guarda este archivo en una ubicación
memorable, como tu Escritorio.

![Diálogo Guardar Registro de Depuración con el enlace a la carpeta de registros de sesión](/screenshots/debug-log-dialog.webp)

Si necesitas el registro de una sesión anterior, haz clic en el enlace **Abrir la carpeta de
registros de sesión** en ese diálogo. El informe solo contiene el registro de la sesión actual; el
enlace abre en tu administrador de archivos la carpeta que contiene los registros de tus sesiones
anteriores, para que puedas elegir el registro de la sesión en la que ocurrió el problema.

#### 2. Crear un Issue en GitHub

Ve a nuestra [página de GitHub Issues](https://github.com/rayforge-org/rayforge/issues/new/choose) y
crea un nuevo issue. Por favor proporciona un título claro y una descripción detallada del problema:

- **¿Qué hiciste?** (ej., "Intenté conectar a mi láser después de iniciar la app.")
- **¿Qué esperabas que pasara?** (ej., "Esperaba que conectara exitosamente.")
- **¿Qué pasó realmente?** (ej., "Se quedó desconectado y el registro mostró errores de timeout.")

#### 3. Adjuntar el Reporte

**Arrastra y suelta el archivo `.zip`** que guardaste en la caja de descripción del issue de GitHub.
Esto lo subirá y adjuntará a tu reporte.

## ¿Qué Hay en el Reporte de Depuración?

El archivo `.zip` generado contiene información técnica que nos ayuda a diagnosticar el problema
rápidamente. Incluye:

- **Ajustes de Máquina y Aplicación:** Tus configuraciones de máquina guardadas y preferencias de
  aplicación, lo cual nos ayuda a reproducir tu configuración.
- **Dialectos Personalizados:** Cualquier dialecto G-code personalizado que hayas creado o
  modificado.
- **Configuración de Addons:** La lista de addons habilitados/deshabilitados.
- **Registros de Comunicación:** Un registro detallado de los datos enviados entre Rayforge y tu
  láser.
- **Información del Sistema:** Tu sistema operativo y las versiones de Rayforge y bibliotecas clave
  instaladas.
- **Estado de la Aplicación:** Otra información interna que puede ayudar a localizar la fuente de un
  error.
- **Proyecto Actual (opcional):** Tu archivo de proyecto, que contiene tu diseño, si dejas
  habilitada la opción **Incluir proyecto actual** al guardar el reporte.

> **Nota de Privacidad:** Si la opción **Incluir proyecto actual** está habilitada (lo está por
> defecto), el reporte **sí** incluye tu archivo de proyecto, que contiene tu diseño. Aparte de eso,
> no incluye datos personales del sistema operativo; solo contiene información directamente
> relacionada con la aplicación Rayforge y su conexión a tu láser.

Gracias por ayudarnos a mejorar Rayforge
