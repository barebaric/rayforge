---
description:
  "Configura los ajustes generales de la máquina en Rayforge: establece el nombre, selecciona un
  controlador y configura velocidades y aceleración."
---

# Ajustes generales

La página General en los Ajustes de máquina contiene el nombre de la máquina, la selección del
controlador y los ajustes de conexión, así como los parámetros de velocidad.

![Ajustes generales](/screenshots/machine-settings-general.webp)

## Nombre de la máquina

Dale a tu máquina un nombre descriptivo. Esto ayuda a identificarla en el desplegable de selección
cuando tienes varias máquinas configuradas.

## Controlador

Selecciona el controlador que corresponda al control de tu máquina. El controlador gestiona la
comunicación entre Rayforge y el hardware.

Los dispositivos GRBL pueden conectarse por USB/serie o por red:

- **GRBL (USB/Serial)** — Controlador con contador de búfer, detección de bloqueos y recuperación de
  paradas. Su pila del protocolo GRBL se ejecuta en Rust. Recomendado para la mayoría de
  dispositivos GRBL
- **GRBL (USB/Serial — compatibility mode)** — Controlador de protocolo ping-pong. Envía una línea,
  espera "ok", envía la siguiente. Sin gestión de búfer ni detección de bloqueos. Solo necesario
  cuando el controlador estándar genera falsas alarmas o errores de comunicación
- **GRBL (Bluetooth)** — Conexión Bluetooth Classic SPP/RFCOMM para controladores emparejados en el
  sistema operativo
- **grblHAL (Telnet)** — Conexión TCP sin procesar (telnet) para controladores grblHAL en red y para
  el puente telnet de ESP3D
- **FluidNC / ESP3D (Web API)** — Controlador HTTP/WebSocket para controladores FluidNC y ESP3D v3,
  con carga de archivos y soporte de ajustes del dispositivo

Las máquinas xTool por Wi-Fi usan sus propios controladores experimentales; consulta
[xTool por Wi-Fi](xtool) para D1/D1 Pro y M2.

Los controladores basados en Ruida son compatibles con el controlador **Ruida RPA**, que se conecta
directamente por USB o UDP, o vía TUI RPC a través del Ruida Protocol Analyzer. Su campo USB ofrece
un desplegable de dispositivos conectados con coincidencia VID:PID, y honra el ajuste de Modo de
Potencia de cada paso: Dinámico activa el escalado de potencia del controlador y Constante lo
desactiva. El comportamiento de la potencia se ajusta con las opciones del controlador **Power
Scaling**, **VECTOR power floor** e **IMAGE power bias**: el escalado de potencia eleva la potencia
mínima emitida a medida que la velocidad de corte del flujo de trabajo disminuye, el suelo de
potencia vector compensa el sobre-quemado en los extremos de las líneas, y el sesgo de imagen
compensa los tubos CO2 que no disparan con potencias muy bajas.

### Epilog

Los láseres Epilog con puerto Ethernet (Zing 16, Zing 24/6030, Helix 18 y Helix 24) usan el
controlador **Epilog Zing** o **Epilog Helix**. Los trabajos se codifican como trabajos de impresión
de Epilog y se suben a la cola de impresión de la máquina; inícielos desde la lista de trabajos del
láser. El controlador solicita la dirección IP, el puerto de impresión (515 por defecto), el nombre
de la cola de impresión (vacío por defecto; indíquelo solo si su servidor de impresión lo requiere),
un prefijo opcional para el nombre del trabajo, una opción de enfoque automático, la resolución de
trama (Zing: 100–1000 DPI; Helix: 75–1200 DPI) y la frecuencia vectorial (10–5000 Hz).

El protocolo de impresión no ofrece control remoto, por lo que Rayforge no puede llevar a origen,
desplazar, consultar el estado ni mover el cabezal en estas máquinas, y el enfoque y el aire
asistido se ajustan en el láser. El enfoque automático del hardware se puede activar en las opciones
del controlador. El lenguaje de trabajo siempre direcciona una página con origen superior izquierdo,
por lo que el origen de coordenadas es fijo en **Superior izquierda**. **Enviar** sube el trabajo y
**Enmarcar** sube un trabajo de contorno con el haz apagado que se inicia de la misma forma. La
máquina no informa nada mientras recibe un trabajo, así que el estado de la máquina en la barra
superior muestra **Transfiriendo trabajo…** durante la subida y una notificación confirma cuando el
láser lo ha aceptado; inícielo desde su lista de trabajos. La velocidad se convierte a la escala
porcentual de la máquina: Rayforge usa 6000 mm/min como referencia del 100 %, de modo que 600 mm/min
son el 10 %. Los grabados con tramado y umbral se envían como filas de trama de 1 bit nativas; los
grabados con modulación de potencia (escala de grises) usan el modo de potencia por punto de la
máquina. Los trabajos rotativos no son compatibles.

### Vinculación del Puerto Serie

En lugar de una ruta de dispositivo (p. ej. `/dev/ttyUSB0` o `COM3`), el campo del puerto serie
también acepta un identificador USB `VID:PID` como `0403:6001`. Cuando una máquina se vincula por
VID:PID, la reconexión automática la sigue a su nuevo puerto después de que el sistema operativo
reenumere los dispositivos USB — por ejemplo tras un reinicio o al desenchufar y volver a enchufar.
Puedes encontrar el VID:PID de un dispositivo en la salida de `lsusb` (Linux) o en el Administrador
de dispositivos → Identificadores de hardware (Windows).

Tras seleccionar un controlador, aparecerán debajo del selector los ajustes específicos de conexión
(p. ej., puerto serie, baud rate). Estos varían según el controlador elegido.

### Velocidades de Transmisión Personalizadas

El selector de velocidad de transmisión enumera las velocidades comunes, pero acepta cualquier valor
entre 300 y 4000000 bits por segundo. Elige **Personalizado...** al final de la lista e introduce la
velocidad que usa tu firmware — por ejemplo `500000`. Una velocidad personalizada configurada
permanece visible en el selector.

<!-- prettier-ignore-start -->
:::tip
Un banner de error en la parte superior de la página te avisa si el controlador no está
configurado o si encuentra un problema.
:::
<!-- prettier-ignore-end -->

## Velocidades y aceleración

Estos ajustes controlan las velocidades máximas y la aceleración. Se usan para la estimación del
tiempo de trabajo y la optimización de trayectorias.

### Velocidad máxima de desplazamiento

La velocidad máxima para movimientos rápidos (sin corte) cuando el láser está apagado y el cabezal
se mueve a una nueva posición.

- **Rango típico**: 2000–5000 mm/min
- **Nota**: La velocidad real también está limitada por los ajustes de tu firmware. Este campo está
  deshabilitado si el dialecto de G-code seleccionado no permite especificar una velocidad de
  desplazamiento.

### Velocidad máxima de corte

La velocidad máxima permitida durante las operaciones de corte o grabado.

- **Rango típico**: 500–2000 mm/min
- **Nota**: Operaciones individuales pueden usar velocidades inferiores

### Aceleración

La tasa a la que la máquina acelera y desacelera, usada para estimaciones de tiempo y para calcular
la distancia de overscan predeterminada.

- **Rango típico**: 500–2000 mm/s²
- **Nota**: Debe coincidir o ser inferior a los ajustes de aceleración del firmware

<!-- prettier-ignore-start -->
:::tip
Comienza con valores de velocidad conservadores y auméntalos gradualmente. Observa tu máquina
para detectar saltos de correa, bloqueos de motor o pérdida de precisión de posicionamiento.
:::
<!-- prettier-ignore-end -->

## Exportar un perfil de máquina

Haz clic en el icono de compartir en la barra de encabezado del diálogo de ajustes para exportar la
configuración actual de la máquina. Elige una carpeta para guardar. Se creará un archivo ZIP con los
ajustes de la máquina y su dialecto de G-code, que puedes compartir con otros usuarios o importar en
otro sistema.

## Ver también

- [Configuración Inicial](../getting-started/first-time-setup.md) - Crea una máquina paso a paso con
  el asistente de configuración
- [Ajustes de hardware](hardware) - Dimensiones del área de trabajo y configuración de ejes
- [Ajustes de dispositivo](device) - Leer y escribir ajustes del firmware en el controlador
