---
description:
  "Configure la calibración de la cámara en Rayforge para la alineación precisa de la pieza de
  trabajo. Use su cámara para previsualizar y posicionar diseños en materiales."
---

# Integración de Cámara

Rayforge admite la integración de cámaras para una alineación y posicionamiento precisos, usando
cámaras USB locales o cámaras de red (instantánea HTTP, transmisión HTTP/MJPEG o RTSP). La función
de superposición de cámara te permite ver exactamente dónde tu láser va a cortar o grabar en el
material, eliminando las conjeturas y reduciendo el desperdicio de material.

![Ajustes de Cámara](/screenshots/machine-settings-camera.webp)

## Flujo de trabajo de configuración

La configuración de una cámara se puede realizar mediante el
[Asistente de cámara](#paso-2-asistente-de-cámara) guiado — un flujo único que cubre la
configuración de imagen, la calibración de lente y la alineación — o configurando cada área
manualmente desde el panel de propiedades de la cámara. En cualquier caso, la configuración cubre
cuatro áreas:

1. **Añadir una cámara** — Conecta tu cámara y agrégala a la configuración de la máquina
2. **Ajustar la configuración de imagen** — Ajusta brillo, contraste, balance de blancos y reducción
   de ruido
3. **Calibrar la lente** — Corrige la distorsión con la calibración automática del asistente de
   cámara o con coeficientes manuales
4. **Alinear la cámara** — Mapa los píxeles de la cámara a las coordenadas de la máquina para un
   posicionamiento preciso

El panel de propiedades de la cámara muestra los íconos de estado de calibración y alineación de un
vistazo:

- ✓ **Calibración de lente** — La calibración se ha realizado
- ⚠ **Alineación de imagen** — Advertencia cuando la alineación debe rehacerse (p. ej., después de
  la calibración de lente)
- ✓ **Alineación de imagen** — La alineación está actualizada y es válida

---

## Paso 1: Añadir una cámara

### Requisitos de Hardware

**Cámaras locales compatibles:**

- Cámaras web USB (más común)
- Cámaras integradas de laptop (si ejecutas Rayforge en una laptop cerca de la máquina)
- Cualquier cámara soportada por Video4Linux2 (V4L2) en Linux o DirectShow en Windows

**Configuración recomendada:**

- Cámara montada sobre el área de trabajo con vista clara del material
- Condiciones de iluminación consistentes
- Cámara posicionada para capturar el área de trabajo del láser
- Montaje seguro para prevenir el movimiento de la cámara

### Añadir una cámara local

1. **Conecta tu cámara** a tu computadora vía USB

2. **Abre Ajustes de Cámara:**
   - Navega a **Máquina → Ajustes Actuales de Máquina → Cámara**

3. **Añade una nueva cámara:**
   - Haz clic en el botón "+" para añadir una cámara
   - Elige **Local camera** como tipo de fuente
   - Ingresa un nombre descriptivo (ej., "Cámara Superior", "Cámara Área de Trabajo")
   - Selecciona el dispositivo del menú desplegable

4. **Habilita la cámara:**
   - Activa el interruptor de habilitación de cámara
   - La transmisión en vivo debería aparecer en tu lienzo

---

## Paso 2: Asistente de cámara

El **Asistente de cámara** ejecuta la configuración completa de la cámara en un único flujo guiado,
cubriendo las tres áreas en orden — configuración de imagen, calibración de lente y alineación de
imagen. Se inicia desde:

- La fila **Asistente de cámara** en el panel de propiedades de la cámara — haz clic en **Start**
- Automáticamente desde el [asistente de configuración](../getting-started/first-time-setup.md)
  cuando activas una cámara en su paso de cámara y continúas

### Paso 2.1: Ajustar la configuración de imagen

![Diálogo de Configuración de Imagen](/screenshots/machine-settings-camera-image-settings.webp)

La configuración de imagen es la primera etapa del asistente de cámara — se abre ahí y te permite
establecer la resolución, el balance de blancos, el brillo, el contraste y la reducción de ruido. Si
no ejecutaste el asistente, o quieres ajustar los valores que estableció, haz clic en **Configure**
junto a **Image Settings** en las propiedades de la cámara para abrir el diálogo de configuración de
imagen. Ajusta estos parámetros para obtener una vista de cámara clara:

| Ajuste                 | Descripción                                                                               |
| ---------------------- | ----------------------------------------------------------------------------------------- |
| **Brillo**             | Brillo general de la imagen (-100 a +100)                                                 |
| **Contraste**          | Definición de bordes y contraste (0 a 100)                                                |
| **Preferir YUYV**      | Usar YUYV sin comprimir en lugar de MJPEG. Más lento pero puede solucionar algunos fallos |
| **Transparencia**      | Opacidad de la superposición en el lienzo (0% opaco a 100% transparente)                  |
| **Balance de Blancos** | Corrección de temperatura de color (Auto o 2500-10000K)                                   |
| **Reducción de Ruido** | Reducción de ruido temporal (0.0 a 0.95)                                                  |

La opción YUYV es útil si tu cámara produce imágenes con tono verdoso con el formato MJPEG
predeterminado. Ten en cuenta que YUYV no está comprimido y puede reducir la resolución disponible o
la tasa de fotogramas en conexiones USB 2.0.

### Paso 2.2: Calibración de lente

Si tu cámara tiene una lente gran angular o está montada en ángulo, la imagen puede mostrar
curvatura visible — las líneas rectas aparecen dobladas, especialmente cerca de los bordes del
encuadre. Esto se llama distorsión de lente, y puede afectar la alineación incluso si tus puntos de
alineación están medidos con cuidado.

La calibración de lente es la segunda etapa del asistente de cámara. Te permite elegir cómo corregir
la distorsión:

- **Automatic** — captura fotogramas de un patrón de calibración impreso; el asistente calcula el
  modelo de distorsión por ti
- **Manual** — ingresa los coeficientes radiales (k1–k3) y tangenciales (p1–p2) manualmente
- **Skip** — deja la distorsión sin corregir; puedes calibrar más tarde

#### Calibración automática

Para la calibración **Automatic**, el asistente te guía para capturar varias imágenes de un patrón
de calibración impreso desde diferentes posiciones en la cama, y luego calcula un modelo de
distorsión automáticamente.

![Asistente — Configuración de Tarjeta](/screenshots/machine-settings-camera-lens-calibration-wizard-card.webp)

Primero elige un **Pattern Type**:

| Patrón            | Notas                                                                         |
| ----------------- | ----------------------------------------------------------------------------- |
| **ChArUco Board** | Tablero de ajedrez con marcadores. Más preciso; necesita una buena impresora. |
| **Marker Grid**   | Marcadores ArUco o AprilTag independientes. Tolera vistas parciales.          |
| **Dot Grid**      | Puntos negros, en filas o en filas escalonadas. Barato, menos preciso.        |

1. Establece el **Ancho** y **Alto** de tu hoja impresa. La vista previa se actualiza en tiempo real
   — el patrón debe cubrir aproximadamente el 70% de la vista de la cámara.
2. Haz clic en **Save to PDF** para exportar el patrón para imprimir, luego imprímelo y colócalo en
   la cama láser.

![Asistente — Captura](/screenshots/machine-settings-camera-lens-calibration-wizard-capture.webp)

3. Mueve el patrón a diferentes posiciones y ángulos dentro de la vista de la cámara y haz clic en
   **Capture Frame** para cada posición. Apunta a al menos 8 capturas que cubran todo el encuadre,
   incluyendo esquinas y bordes. La barra de progreso y los indicadores de estado muestran la
   calidad de captura.
4. Cuando se hayan capturado suficientes fotogramas, haz clic en **Calibrate**. El asistente muestra
   el resultado — confírmalo con **Save Calibration** para aplicarlo (solo **Discard** descarta el
   resultado) — y la superposición de la cámara ahora muestra una imagen corregida y recta.

#### Corrección que conserva el contenido

Enderezar un objetivo gran angular cambia dónde cae el contenido de la imagen. Rayforge ajusta la
imagen corregida para que todo el encuadre de la cámara siga visible en lugar de recortar los bordes
exteriores. Las esquinas del encuadre pueden mostrar cuñas negras donde la cámara no tiene
cobertura, pero los objetos cerca del borde del encuadre permanecen a la vista en la vista previa de
calibración de la lente.

![Calibración de la lente con una cámara gran angular corregida](/screenshots/machine-settings-camera-fisheye-compensation.webp)

Las cámaras calibradas y alineadas con una versión anterior de Rayforge siguen funcionando sin
repetir ninguno de los dos pasos: se reutilizan la calibración y los puntos de alineación guardados,
y la alineación se asigna automáticamente al encuadre corregido.

#### Uso de un patrón ya impreso

Los campos de **Pattern Geometry** describen la hoja en unidades físicas — recuentos de cuadrícula,
tamaños de elementos y las distancias entre ellos. Editarlos cambia el asistente a medir una hoja
existente en lugar de sugerir una nueva, así puedes calibrar con un patrón que imprimiste antes o
que venía con tu máquina.

Mide la hoja después de imprimirla e introduce las dimensiones impresas en lugar de las nominales:
las impresoras escalan, y un pequeño porcentaje de error de escala aparece directamente en el
resultado de calibración. Si cambias un campo de geometría, la sugerencia de **Card Size** se
ignora, porque tus medidas ahora deciden el patrón.

Para un **Marker Grid**, el **Marker Dictionary** debe coincidir con la familia con la que se
imprimió la hoja (ArUco o AprilTag — Rayforge refina las esquinas en consecuencia). Si los ids
impresos no empiezan en 0, por ejemplo una baldosa de un conjunto mayor, pon el primer id de la hoja
en **Marker ID Offset**; los marcadores fuera del rango descrito se ignoran.

La numeración sigue la esquina de **ID Origin**, que contiene el id de desplazamiento, y el **ID
Order**: los ids consecutivos avanzan primero a lo largo de las filas, o primero a lo largo de las
columnas. El valor predeterminado — esquina superior izquierda, primero filas — coincide con los
tableros del propio OpenCV. Para describir tu hoja, encuentra el marcador con el id más bajo y elige
la esquina donde se encuentra; luego comprueba si el siguiente id está a su lado (filas) o debajo
(columnas).

Las hojas de puntos vienen en dos disposiciones, y los campos **Row Spacing** y **Row Offset** le
dicen a Rayforge cuál tienes:

- **Rows in a rectangle** — cada fila está alineada. Deja **Row Offset** en 0.
- **Rows staggered** — cada segunda fila está desplazada lateralmente, a menudo medio paso, lo que
  da una disposición hexagonal. Pon la distancia entre filas en **Row Spacing** y el desplazamiento
  lateral en **Row Offset**.

Rayforge sugiere una hoja escalonada por defecto, así que si tu hoja es un rectángulo simple,
devuelve **Row Offset** a 0.

:::tip

Una hoja de puntos no indica hacia dónde está arriba, así que Rayforge lee su orientación de la
vista y de la propia geometría del patrón. Esto vale mientras la hoja mantenga aproximadamente la
misma orientación entre capturas — así que con **Dot Grid**, no gires la hoja un cuarto de vuelta
entre tomas. Las filas escalonadas ayudan, porque el desplazamiento rompe la simetría de un
rectángulo simple. Los patrones ChArUco y ArUco llevan su propia orientación y no tienen esa
restricción; prefiérelos cuando puedas elegir.

:::

#### Calibración manual

![Diálogo de Calibración de Lente](/screenshots/machine-settings-camera-lens-calibration.webp)

Para coeficientes manuales o para ajustar finamente el resultado después de una calibración
automática, abre el diálogo de calibración de lente haciendo clic en **Configure** junto a **Lens
Calibration** en las propiedades de la cámara. Desde aquí puedes ajustar los coeficientes de
distorsión manualmente — ajusta finamente los parámetros radiales (k1–k3) y tangenciales (p1–p2).

### Paso 2.3: Alineación de imagen

![Diálogo de Alineación de Imagen](/screenshots/machine-settings-camera-image-alignment.webp)

La alineación de imagen es la etapa final del asistente de cámara. La alineación de cámara calibra
la relación entre los píxeles de la cámara y las coordenadas del mundo real, permitiendo el
posicionamiento preciso. El asistente usa el mismo procedimiento descrito aquí, y aplicar la
alineación finaliza el asistente. Finalizar sin una alineación aplicada muestra primero una
advertencia, porque entonces la vista de la cámara no puede mapearse con precisión sobre el área de
trabajo.

#### Por Qué es Necesaria la Alineación

La cámara ve el área de trabajo desde arriba, pero la imagen puede estar:

- Rotada relativa a los ejes de la máquina
- Escalada diferente en direcciones X e Y
- Distorsionada por la perspectiva de la lente

La alineación crea una matriz de transformación que mapea los píxeles de la cámara a las coordenadas
de la máquina.

#### Procedimiento de Alineación

1. **Abre el Diálogo de Alineación:**
   - Haz clic en el botón **Configurar** junto a **Alineación de Imagen** en las propiedades de la
     cámara
   - El diálogo muestra la transmisión de la cámara con la superposición de alineación actual

2. **Coloca marcadores de alineación:**
   - Necesitas al menos 3 puntos de referencia (4 recomendados para mejor precisión)
   - Los puntos de alineación deben estar distribuidos por el área de trabajo
   - Usa posiciones conocidas como:
     - Posición de origen de la máquina
     - Marcas de regla
     - Agujeros de alineación pre-cortados
     - Cuadrícula de calibración

3. **Marca puntos de imagen:**
   - Haz clic en la imagen de la cámara para colocar un punto en una ubicación conocida
   - El widget de burbuja aparece mostrando las coordenadas del punto
   - Repite para cada punto de referencia

4. **Ingresa coordenadas del mundo:**
   - Para cada punto de imagen, ingresa las coordenadas X/Y del mundo real en tu unidad de
     visualización (configurada en los ajustes de la aplicación)
   - Estas son las coordenadas reales de la máquina donde está ubicado cada punto, medidas desde el
     origen del área de trabajo
   - Mide con precisión con una regla o usa posiciones conocidas de la máquina

5. **Aplica la alineación:**
   - Haz clic en **Aplicar** para calcular la transformación
   - La superposición de la cámara ahora estará correctamente alineada

6. **Verifica la alineación:**
   - Mueve la cabeza del láser a una posición conocida
   - Verifica que el punto del láser se alinee con la posición esperada en la vista de la cámara
   - Ajusta volviendo a alinear si es necesario

#### Estado de Alineación

El panel de propiedades de la cámara muestra el estado de alineación con un ícono:

- **Marca de verificación** — La alineación está actualizada y es válida
- **Advertencia** — La alineación debe rehacerse. Esto ocurre cuando se actualiza la calibración de
  lente, porque la corrección de distorsión cambia la imagen de la cámara e invalida la alineación
  existente. Tus puntos de alineación se conservan — simplemente abre el diálogo y haz clic en
  **Aplicar** nuevamente.

#### Flujo de trabajo de ejemplo

1. Mueve el láser a la posición de origen (0, 0) y marca en la cámara
2. Mueve el láser a (100, 0) y marca en la cámara
3. Mueve el láser a (100, 100) y marca en la cámara
4. Mueve el láser a (0, 100) y marca en la cámara
5. Ingresa las coordenadas exactas para cada punto
6. Haz clic en **Aplicar** y verifica

<!-- prettier-ignore-start -->
:::tip[Mejores Prácticas]
- Usa puntos en las esquinas de tu área de trabajo para máxima cobertura
- Evita agrupar puntos en una área
- Mide las coordenadas del mundo cuidadosamente - la precisión aquí determina la calidad general de
  la alineación
- Vuelve a alinear si mueves la cámara o cambias la distancia de enfoque
- Vuelve a alinear después de actualizar la calibración de lente
- Guarda tu alineación - persiste entre sesiones
:::
<!-- prettier-ignore-end -->

---

## Usando la Superposición de Cámara

Una vez alineada, la superposición de cámara ayuda a posicionar trabajos con precisión. Actívala
haciendo clic en el icono de cámara en la barra de herramientas de la ventana principal.

---

### Vista fuera del área de trabajo

La cámara normalmente ve más que solo el área de trabajo. En Configuración de máquina → Cámara →
Vista fuera del área de trabajo, puedes mostrar un borde adicional semitransparente con la imagen de
la cámara alrededor del área de trabajo, lo que facilita posicionar las piezas.

![Vista de la cámara fuera del área de trabajo](/screenshots/main-camera-outside-view.webp)

- **Mostrar fuera del área de trabajo** activa o desactiva el borde. Está desactivado por defecto y
  requiere una cámara alineada.
- **Margen** controla hasta dónde se extiende el borde más allá del área de trabajo, hasta 100 mm.
- **Transparencia** controla la visibilidad del borde.

Las zonas que la cámara no puede ver permanecen transparentes en lugar de mostrarse en negro, y el
borde termina donde la cámara deja de ver. Los objetos que sobresalen por encima de la cama, como el
pórtico, pueden aparecer desplazados en el borde, porque la imagen de la cámara está alineada con el
plano de la cama.

---

### Múltiples Cámaras

Rayforge soporta múltiples cámaras para diferentes vistas o máquinas:

- Añade múltiples cámaras en preferencias
- Cada cámara puede tener alineación independiente
- Cambia entre cámaras usando el selector de cámara
- Casos de uso:
  - Vista superior + vista lateral para objetos 3D
  - Diferentes cámaras para diferentes máquinas
  - Cámara gran angular + cámara de detalle

---

## Solución de Problemas

### Cámara No Detectada

**Problema:** La cámara no aparece en la lista de dispositivos.

**Soluciones:**

**Linux:** Verifica si la cámara es reconocida por el sistema:

```bash
# Listar dispositivos de video
ls -l /dev/video*

# Verificar cámara con v4l2
v4l2-ctl --list-devices

# Probar con otra aplicación
cheese  # o VLC, etc.
```

**Para usuarios de Snap:**

```bash
# Conceder acceso a la cámara
sudo snap connect rayforge:camera
```

**Windows:**

- Revisa el Administrador de Dispositivos para la cámara en "Cámaras" o "Dispositivos de imagen"
- Asegúrate de que ninguna otra aplicación esté usando la cámara (cierra Zoom, Skype, etc.)
- Prueba un puerto USB diferente
- Actualiza los controladores de la cámara

### La Cámara Muestra Pantalla Negra

**Problema:** La cámara es detectada pero no muestra imagen.

**Posibles causas:**

1. **Cámara en uso por otra aplicación** - Cierra otras aplicaciones de video
2. **Dispositivo incorrecto seleccionado** - Prueba diferentes IDs de dispositivo
3. **Permisos de cámara** - En Linux Snap, asegúrate de que la interfaz de cámara esté conectada
4. **Problema de hardware** - Prueba la cámara con otra aplicación

**Soluciones:**

```bash
# Linux: Liberar dispositivo de cámara
sudo killall cheese  # u otras aplicaciones de cámara

# Verificar qué proceso está usando la cámara
sudo lsof /dev/video0
```

### Alineación No Precisa

**Problema:** La superposición de cámara no coincide con la posición real del láser.

**Diagnóstico:**

1. **Puntos de alineación insuficientes** - Usa al menos 4 puntos
2. **Errores de medición** - Verifica doblemente las coordenadas del mundo
3. **Cámara movida** - Vuelve a alinear si la posición de la cámara cambió
4. **Distorsión no lineal** - Puede necesitar calibración de lente

**Mejora la precisión:**

- Usa más puntos de alineación (6-8 para áreas muy grandes)
- Distribuye los puntos por toda el área de trabajo
- Mide las coordenadas del mundo muy cuidadosamente
- Usa comandos de movimiento de la máquina para posicionar precisamente el láser en coordenadas
  conocidas
- Vuelve a alinear después de cualquier ajuste de la cámara

### Calidad de Imagen Pobre

**Problema:** La imagen de la cámara está borrosa, oscura o deslavada.

**Soluciones:**

1. **Ajusta brillo/contraste** en ajustes de cámara
2. **Mejora la iluminación** - Añade iluminación consistente del área de trabajo
3. **Limpia la lente de la cámara** - El polvo y escombros reducen la claridad
4. **Revisa el enfoque** - El autoenfoque puede no funcionar bien; usa manual si es posible
5. **Reduce la transparencia** temporalmente para ver la imagen de la cámara más claramente
6. **Prueba diferentes ajustes** de balance de blancos
7. **Ajusta la reducción de ruido** si la imagen aparece granulada

### Retraso o Tartamudeo de la Cámara

**Problema:** La transmisión de cámara en vivo es entrecortada o retrasada.

**Soluciones:**

- Reduce la resolución de la cámara en ajustes del dispositivo (si es accesible)
- Cierra otras aplicaciones que usen CPU/GPU
- Actualiza los controladores de gráficos

---

## Cámaras de red

Rayforge admite cámaras locales y cámaras de red mediante instantáneas HTTP, transmisiones
HTTP/MJPEG y RTSP. Las cámaras locales se detectan automáticamente; las cámaras de red se añaden
introduciendo directamente su URL. **Daemon camera** enumera las cámaras anunciadas por un demonio
raydriver remoto; consulta [Dispositivos remotos](remote.md) para configurar el demonio.

### Añadir una cámara de red

1. Abre **Máquina → Ajustes Actuales de Máquina → Cámara**.
2. Haz clic en **+** y elige **HTTP snapshot URL**, **HTTP stream URL** o **RTSP stream**.
3. Introduce un nombre y la URL, por ejemplo:
   - Instantánea HTTP: `http://192.168.1.50:8080/media/getCapturePhoto`
   - Transmisión HTTP/MJPEG: `http://192.168.1.50/mjpeg`
   - RTSP: `rtsp://192.168.1.50/stream`
4. Activa la cámara. La transmisión debería aparecer en el lienzo.

El perfil del dispositivo Creality Falcon A1 Pro incluye una cámara de instantáneas HTTP
preconfigurada y desactivada. En **Máquina → Ajustes Actuales de Máquina → Cámara**, selecciona
**Falcon A1 Pro Camera** y sustituye `<laser-ip>` en la URL del campo **Source** por la dirección IP
accesible de la máquina. Confirma la URL válida con **Enter** o haciendo clic fuera del campo y,
después, activa la cámara manualmente. También puedes usar la dirección IP asignada al Falcon en tu
red Wi-Fi.

Más adelante puedes editar el campo **Source** sin perder la calibración ni la alineación. Al editar
la URL, la cámara se desactiva inmediatamente. El interruptor de activación permanece deshabilitado
hasta que se aplique una URL válida; después, vuelve a activar la cámara manualmente. Rayforge
comprueba que el esquema de la URL coincida con el tipo de fuente (`http://`, `https://`, `rtsp://`
o `rtsps://`).

### Añadir una cámara del demonio

Usa esta opción cuando la cámara esté conectada al ordenador que ejecuta el demonio raydriver en
lugar de a tu ordenador.

1. Abre **Máquina → Ajustes Actuales de Máquina → Cámara**.
2. Haz clic en **+** y elige **Daemon camera** como tipo de fuente.
3. Selecciona el demonio. La lista contiene las máquinas remotas configuradas en Rayforge.
4. Selecciona una de las cámaras que anuncia el demonio. Rayforge rellena la URL y el tipo de fuente
   de red correspondiente.
5. Activa la cámara.

Si no aparece ningún demonio, configura primero la máquina remota; consulta
[Dispositivos remotos](remote.md).

![Añadir una cámara del demonio](/screenshots/machine-settings-remote-camera.webp)

### Problemas de conexión

Si no aparece ninguna imagen, comprueba la dirección IP, el esquema de la URL y que la cámara y el
ordenador puedan comunicarse en la misma red. Para instantáneas HTTP, Rayforge conserva la última
imagen válida y vuelve a intentarlo con una frecuencia reducida.

---

## Páginas Relacionadas

- [Vista Previa 3D](../ui/3d-preview.md) — Visualizar ejecución con superposición de cámara
- [Enmarcando Trabajos](../features/framing-your-job.md) — Verificar posición del trabajo
- [Ajustes Generales](general) — Configuración de máquina
