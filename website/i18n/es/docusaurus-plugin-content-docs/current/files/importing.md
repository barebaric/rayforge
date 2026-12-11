# Importar archivos

Rayforge admite la importación de varios formatos de archivo, tanto vectoriales como de mapa de
bits. Esta página explica cómo importar archivos y optimizarlos para obtener los mejores resultados.

## Formatos de archivo admitidos

### Formatos vectoriales

| Formato         | Extensión         | Método de importación                            | Mejor para                            |
| --------------- | ----------------- | ------------------------------------------------ | ------------------------------------- |
| **SVG**         | `.svg`, `.svgz`   | Vectores directos o trazo                        | Gráficos vectoriales, logos, diseños  |
| **DXF**         | `.dxf`            | Vectores directos                                | Planos CAD, diseños técnicos          |
| **CorelDRAW**   | `.cdr`            | Vectores directos                                | Dibujos de CorelDRAW                  |
| **PDF**         | `.pdf`            | Vectores directos o trazo                        | Documentos con contenido vectorial    |
| **LightBurn**   | `.lbrn`, `.lbrn2` | Vectores directos                                | Proyectos LightBurn                   |
| **Ruida**       | `.rd`             | Vectores directos                                | Archivos de trabajo controlador Ruida |
| **Illustrator** | `.ai`             | Vectores directos o trazo                        | Logotipos de Illustrator              |
| **EPS**         | `.eps`, `.ps`     | Vectores directos o trazo (requiere Ghostscript) | Logotipos, arte para impresión        |
| **HPGL**        | `.plt`, `.hpgl`   | Vectores directos                                | Archivos de plóter y plóter de corte  |
| **G-code**      | `.gcode`, `.nc`   | Vectores directos                                | Salida de G-code de CAM y láser       |

### Formatos de mapa de bits

| Formato  | Extensión       | Método de importación | Mejor para                             |
| -------- | --------------- | --------------------- | -------------------------------------- |
| **PNG**  | `.png`          | Trazo a vectores      | Fotos, imágenes con transparencia      |
| **JPEG** | `.jpg`, `.jpeg` | Trazo a vectores      | Fotos, imágenes de tono continuo       |
| **BMP**  | `.bmp`          | Trazo a vectores      | Gráficos simples, capturas de pantalla |
| **GIF**  | `.gif`          | Trazo a vectores      | Gráficos simples, animaciones          |
| **TIFF** | `.tif`, `.tiff` | Trazo a vectores      | Escaneos, arte para impresión          |
| **WebP** | `.webp`         | Trazo a vectores      | Imágenes web                           |

<!-- prettier-ignore-start -->
:::note[Importación de mapa de bits]
Todas las imágenes de mapa de bits se **trazan** para crear trazados vectoriales que pueden
utilizarse en operaciones láser. La calidad depende de la configuración del trazado.
:::
<!-- prettier-ignore-end -->

---

## Importar archivos

### El diálogo de importación

Rayforge cuenta con un diálogo de importación unificado que proporciona vista previa en tiempo real
y opciones de configuración para todos los tipos de archivo admitidos. El diálogo permite:

- **Vista previa de la importación** antes de añadirla al documento
- **Configurar los ajustes de trazado** para imágenes de mapa de bits
- **Elegir el método de importación** para archivos SVG (vectores directos o trazo)
- **Ajustar parámetros** como umbral, invertir y umbral automático

![Diálogo de importación](/screenshots/import-dialog-svg.webp)

**Modo de importación** ofrece las formas en que se puede leer un formato, y solo aparece cuando hay
más de una:

- **Usar vectores originales** importa la geometría guardada en el archivo.
- **Importar imagen completa** trae la imagen como una sola imagen.
- **Trazar imagen** convierte un mapa de bits en vectores; los ajustes de trazado aparecen debajo.

Los formatos con una sola forma de lectura ocultan la elección, y el grupo solo contiene los ajustes
de esa forma.

### Origen de capas

**Origen de capas** decide en qué divide la importación el archivo, y de ahí salen los flujos de
trabajo y los pasos. No cambia los grupos ni las piezas: siempre son la estructura que tiene el
archivo.

Todos los formatos ofrecen **Importación plana**, que pone todo en un flujo de trabajo. Los formatos
que pueden expresar más ofrecen además las capas propias del archivo, y algunos **Colores**, una
unidad por cada color. Al elegir **Importación plana** se oculta la lista de capas, porque no hay
nada que seleccionar.

Un archivo con una sola capa la lista igualmente. La última capa restante no se puede desactivar,
así que una importación siempre trae algo.

### Flujos de trabajo

**Flujo de trabajo** decide adónde van las piezas importadas. **Nuevo flujo de trabajo** es el valor
predeterminado: la importación crea un flujo propio con un paso por capa de origen, de modo que el
contenido importado queda separado del resto del documento. Cada paso se nombra según su operación y
su capa, por ejemplo **Contorno Inside**; con un origen de colores, según la operación y el color,
por ejemplo **Contorno #ff0000**. Si se elige un flujo existente, todas las piezas importadas se
añaden a él.

**Orden de ejecución** aparece mientras está elegido **Nuevo flujo de trabajo**, porque describe el
flujo que crea la importación; un flujo existente ya se ejecuta en su propio orden. Decide si las
capas se ejecutan una tras otra (**Paso a paso**) o si cada pieza se termina en todas sus capas
antes de empezar la siguiente (**Pieza por pieza**). Paso a paso encaja con un archivo cuyas capas
son etapas de un mismo trabajo, como cortar y grabar el mismo dibujo. Pieza por pieza encaja con un
archivo cuyos grupos reúnen las capas de cada pieza.

Cuando los grupos de un archivo reúnen las capas de una pieza, el paso de cada capa tiene como
objetivo el grupo, limitado a esa capa. La fila del objetivo bajo el paso muestra qué capa ejecuta,
por ejemplo **block1 · Inside**, de modo que un bloque puede ser el objetivo de varias operaciones
mientras cada una se ciñe a su propia geometría.

El diálogo se ve igual para todos los formatos. Lo que cambia es lo que cada formato puede expresar:
un archivo vectorial ofrece sus capas, un mapa de bits ofrece los ajustes de trazado, y un formato
sin opciones propias oculta el grupo de ajustes por completo.

Los archivos que traen sus propios grupos, como los bloques DXF y los archivos LightBurn, se
importan con esa estructura: el árbol del documento muestra los grupos anidados tal como están en el
archivo, y cada pieza aparece bajo el grupo al que pertenece. Mover o escalar un grupo mueve todo lo
que contiene. Al recargar el archivo tras una edición se conservan los grupos y cada pieza se
empareja con su equivalente en la nueva versión.

### Método 1: Menú Archivo

1. **Importar archivo** (o Ctrl+I)
2. **Seleccionar el archivo** desde el selector de archivos
3. **Configurar los ajustes de importación** en el diálogo de importación
4. **Vista previa** del resultado antes de importar
5. **Pulsar Importar** para añadir al lienzo y al árbol del documento

### Método 2: Arrastrar y soltar

1. **Arrastrar el archivo** desde el gestor de archivos
2. **Soltar sobre** el lienzo de Rayforge
3. **Configurar los ajustes de importación** en el diálogo de importación
4. **Vista previa** del resultado antes de importar
5. **Pulsar Importar** para añadir al lienzo y al árbol del documento

Rayforge también registra sus formatos de importación en el sistema operativo, así que al hacer
doble clic en un archivo compatible o elegir **Abrir con → Rayforge** se abre directamente el
diálogo de importación.

### Método 3: Línea de comandos

```bash
# Abrir Rayforge con un archivo
rayforge myfile.svg

# Múltiples archivos
rayforge file1.svg file2.dxf
```

### Auto-Redimensionar al importar

Al importar archivos más grandes que el área de trabajo de la máquina, Rayforge automáticamente:

1. **Reduce la escala** del contenido importado para que quepa dentro de los límites de la máquina
2. **Preserva la relación de aspecto** durante el escalado
3. **Centra** el contenido escalado en el espacio de trabajo
4. **Muestra una notificación** con la opción de deshacer el redimensionado

La notificación de redimensionado aparece como un mensaje emergente:

- ⚠️ "El elemento importado era más grande que el área de trabajo y se ha reducido de escala para
  ajustarse."
- Incluye un botón **"Restablecer"** para deshacer el auto-redimensionado
- El mensaje permanece visible hasta que se descarta o se ejecuta la acción de restablecimiento

Esto garantiza que tus diseños siempre se ajusten a las capacidades de tu máquina, dándote la
flexibilidad de restaurar el tamaño original si es necesario.

### Mantener los archivos importados sincronizados

Al importar un archivo, Rayforge conserva un enlace a este en el disco. Si el archivo cambia más
tarde — por ejemplo después de editarlo y guardarlo de nuevo en Inkscape o en tu programa de CAD —
Rayforge ofrece recargar el contenido importado, para que tu proyecto no conserve geometría
obsoleta.

![El diálogo de archivo importado modificado](/screenshots/source-changed-dialog.webp)

Esta función se controla con la opción **Vigilar archivos importados** en Configuración → General.
Cuando está activada (el valor predeterminado), Rayforge comprueba los archivos enlazados mientras
el proyecto está abierto — también justo después de abrirlo — y muestra un diálogo para cada archivo
que haya cambiado en el disco:

- **Recargar** sustituye el contenido importado por la nueva versión. La posición, el tamaño y la
  configuración de las piezas de trabajo afectadas se conservan, y toda la recarga es un único paso
  de deshacer.
- **Ignorar** conserva el contenido actual. Se te preguntará de nuevo la próxima vez que cambie el
  archivo.
- Activa **Recargar siempre este archivo sin preguntar** para recargar ese archivo automáticamente
  de ahora en adelante. Los archivos marcados así se recargan sin preguntar.

Cuando varios archivos enlazados han cambiado a la vez, el diálogo los enumera y te permite elegir
cuáles recargar.

<!-- prettier-ignore-start -->
:::note[La recarga ajusta el documento]
Al recargar, el documento vuelve a coincidir con el archivo: los elementos que se le añadieron
aparecen en el proyecto, los elementos que ya no están en él se eliminan, y las pestañas de
sujeción que queden a más de 1 mm del nuevo contorno se descartan. Los elementos que editaste en
Rayforge se dejan sin cambios. Una notificación resume lo que cambió la recarga.
:::
<!-- prettier-ignore-end -->

### Recarga y reenlace manuales

También puedes recargar o reenlazar manualmente en cualquier momento mediante **Archivo → Recargar
desde el disco** y **Archivo → Reenlazar archivo de origen…**, o a través del menú contextual de la
selección en el lienzo, de la barra lateral o del explorador de activos. **Recargar desde el disco**
vuelve a leer los archivos detrás de las piezas de trabajo seleccionadas. Cuando no se puede
encontrar el archivo enlazado, Rayforge sugiere reenlazarlo en su lugar.

**Reenlazar archivo de origen…** apunta una fuente importada a un archivo diferente. Esto es útil
cuando un archivo se movió o renombró, o cuando un proyecto se abre en otro ordenador y falta el
archivo enlazado. Las piezas de trabajo conservan su posición y configuración y muestran el
contenido del nuevo archivo.

---

## Importación SVG

SVG (Scalable Vector Graphics) es el **formato recomendado** para diseños vectoriales.

<!-- prettier-ignore-start -->
:::tip[Automatizar la asignación de pasos]
Puedes configurar
[Reglas de color](../application-settings/color-rules.md) para asignar automáticamente tipos de paso
(Contorno, Grabado, etc.) según los colores de tu SVG. Cuando existen reglas, el diálogo de
importación agrupa las formas por color por defecto para que las reglas surtan efecto.
:::
<!-- prettier-ignore-end -->

### Opciones de importación en el diálogo

Al importar SVG, el diálogo de importación proporciona un interruptor para elegir entre dos métodos:

#### 1. Usar vectores originales (Recomendado)

Esta opción está habilitada por defecto en el diálogo de importación.

**Cómo funciona:**

- Analiza el SVG y convierte los trazados directamente a geometría de Rayforge
- Preservación de alta fidelidad de curvas y formas
- Mantiene los datos vectoriales exactos

**Ventajas:**

- Mejor calidad y precisión
- Trazados editables
- Tamaño de archivo reducido

**Desventajas:**

- Algunas funciones avanzadas de SVG no son compatibles
- Los SVG complejos pueden tener problemas

**Usar para:**

- Diseños vectoriales limpios de Inkscape, Illustrator
- Complejidad de simple a moderada
- Diseños sin funciones avanzadas de SVG

#### 2. Trazar mapa de bits

Desactiva "Usar vectores originales" para utilizar este método.

**Cómo funciona:**

- Renderiza el SVG primero como imagen de mapa de bits
- Traza la imagen renderizada para crear vectores
- Más compatible pero menos preciso

**Ventajas:**

- Maneja funciones SVG complejas
- Método de respaldo robusto
- Admite efectos y filtros

**Desventajas:**

- Pérdida de calidad por rasterización
- Tamaños de archivo mayores
- Menos preciso

**Usar para:**

- SVG que fallan en la importación directa
- SVG con efectos, filtros, degradados
- Cuando la importación directa produce errores

### Selección de capas y geometría sin agrupar

Con **Usar vectores originales**, la lista **Seleccionar capas** muestra una entrada por cada capa
SVG con nombre (o por color al agrupar por colores). Las formas que quedan fuera de cualquier capa
con nombre se ofrecen como una capa adicional **Sin agrupar**, activada de forma predeterminada,
para que se importen y corten como cualquier otra capa. Desmarcar una capa excluye su geometría
tanto de la vista previa como de las trayectorias de herramienta generadas.

### Vista previa en tiempo real

El diálogo de importación muestra una vista previa en tiempo real de cómo se importará tu SVG:

- Los trazados vectoriales se muestran en una superposición azul
- En modo de trazo, se muestra la imagen original con los trazados trazados
- La vista previa se actualiza en tiempo real al cambiar los ajustes

### Buenas prácticas SVG

**Prepara tu SVG para obtener los mejores resultados:**

1. **Convertir texto a trazados:**
   - Inkscape: `Trazado → Objeto a trazado`
   - Illustrator: `Texto → Crear contornos`

2. **Simplificar trazados complejos:**
   - Inkscape: `Trazado → Simplificar` (Ctrl+L)
   - Eliminar nodos innecesarios

3. **Desagrupar grupos anidados:**
   - Aplanar la jerarquía donde sea posible
   - `Objeto → Desagrupar` (Ctrl+Shift+G)

4. **Eliminar elementos ocultos:**
   - Borrar guías, cuadrículas, líneas de construcción
   - Eliminar objetos invisibles/transparentes

5. **Guardar como SVG simple:**
   - Inkscape: "SVG simple" o "SVG optimizado"
   - No "SVG de Inkscape" (contiene metadatos adicionales)

6. **Verificar las unidades del documento:**
   - Establecer en mm o pulgadas según corresponda
   - Rayforge utiliza mm internamente

**Funciones SVG comunes que pueden no importarse:**

- Degradados (convertir a rellenos sólidos o mapa de bits)
- Filtros y efectos (aplanar a trazados)
- Máscaras y trazados de recorte (expandir/aplanar)
- Imágenes de mapa de bits incrustadas (exportar por separado)
- Texto (convertir a trazados primero)

### Grupos

Los grupos del dibujo llegan como grupos a Rayforge, de modo que una unidad que organizó en su
editor se puede mover, escalar o eliminar como un todo. Los grupos anidados dentro de otros grupos
llegan anidados de la misma forma, por lo que la estructura que organizó es la que edita.

Una capa no es un grupo: sigue siendo una capa, y los grupos dentro de ella se convierten en grupos
del documento. Las formas fuera de cualquier grupo permanecen como piezas independientes, o van a la
capa **Sin agrupar** cuando están fuera de toda capa con nombre.

---

## Importación DXF

DXF (Drawing Exchange Format) es común en software CAD.

### Versiones DXF

Rayforge admite formatos DXF estándar:

- **R12/LT2** (recomendado) - Mejor compatibilidad
- **R13, R14** - Buen soporte
- **R2000+** - Generalmente funciona, pero R12 es más seguro

**Consejo:** Exporta como DXF R12/LT2 para máxima compatibilidad.

### Aplanado de coordenadas Z

Algunos exportadores CAD escriben archivos DXF con geometría a diferentes alturas Z — por ejemplo,
un modelo 3D exportado con los contornos de las caras superior e inferior de una pieza. Rayforge es
un programa 2D: en una máquina con eje Z, dichos valores Z se convierten en movimientos Z reales
dentro del trabajo, y la cabeza puede hundirse por debajo de la superficie del material y chocar.

Cuando un archivo DXF contiene geometría a más de una altura Z, el diálogo de importación ofrece por
ello una opción **Aplanar coordenadas Z** (en el grupo **Geometría**). Viene activada por defecto y
proyecta toda la geometría importada sobre el plano Z=0. Puedes desactivarla para conservar las
alturas Z originales — el diálogo te avisará entonces de que la trayectoria se moverá en Z, lo que
solo es seguro si sabes que tu archivo lo necesita (por ejemplo, para recrear una altura de enfoque
específica por forma).

En los dibujos planos no se muestra la opción; no hay nada que aplanar.

### Reparar contornos abiertos

Los exportadores CAD suelen escribir un contorno como muchas líneas y arcos separados cuyos extremos
apenas se tocan. Un archivo así se importa como un montón de fragmentos abiertos, que no se pueden
desplazar, dividir en piezas ni cortar como trayectoria cerrada: el síntoma típico es que **Objeto →
Dividir** parece no hacer nada.

Los exportadores propensos a esto ofrecen la opción **Reparar contornos abiertos** en el diálogo de
importación. Está desactivada por defecto y aparece en el grupo **Ajustes de importación**. Al
activarla, Rayforge une los segmentos cuyos extremos quedan dentro de la tolerancia **Separación de
unión**, cierra cualquier contorno cuyos propios extremos se encuentren después y descarta los
contornos duplicados. Nunca se mueven puntos existentes: cada unión se salva con un segmento recto,
de modo que la forma crece como mucho la tolerancia en cada punto de unión.

Deje **Separación de unión** en el mínimo para que Rayforge elija una tolerancia acorde al tamaño
del dibujo. Auméntela si tras la importación quedan contornos abiertos: el diálogo indica cuántos
quedaron. Si es demasiado alta, contornos no relacionados podrían unirse.

### Bloques

Los archivos CAD suelen agrupar piezas repetidas o relacionadas en bloques y las colocan con
entidades INSERT. Rayforge importa cada INSERT como un grupo, de modo que una pieza usada varias
veces llega como un grupo que puedes mover, escalar o eliminar como una unidad. El contenido que no
forma parte de un bloque sigue siendo una pieza de trabajo independiente.

Todas las piezas de un bloque permanecen en un solo grupo, aunque el contenido del bloque se reparta
entre varias capas: el paso de cada capa tiene como objetivo el grupo y ejecuta solo la geometría de
esa capa, y el bloque sigue pudiéndose mover, escalar o eliminar como una unidad.

### Consejos para importación DXF

**Antes de exportar desde CAD:**

1. **Simplificar el dibujo:**
   - Eliminar capas innecesarias
   - Borrar cotas y anotaciones
   - Eliminar objetos 3D (usar proyección 2D)

2. **Verificar unidades:**
   - Comprobar las unidades del dibujo (mm vs pulgadas)
   - Rayforge asume mm por defecto

3. **Aplanar capas:**
   - Considerar exportar solo las capas relevantes
   - Ocultar o eliminar capas de construcción

4. **Usar precisión adecuada:**
   - La precisión láser es típicamente de 0,1 mm
   - No especifiques demasiada precisión

**Después de importar:**

- Verificar la escala (las unidades DXF pueden necesitar ajuste)
- Comprobar que todos los trazados se importaron correctamente
- Eliminar elementos de construcción no deseados

---

## Importación de CorelDRAW

Los archivos de CorelDRAW (`.cdr`) se leen de forma nativa, sin necesidad de tener CorelDRAW
instalado. Rayforge lee los dibujos de CorelDRAW 7 a X7, tanto archivos planos como los paquetes ZIP
de versiones posteriores.

**Funciones admitidas:**

- ✓ Curvas, trazados, arcos, elipses y rectángulos redondeados
- ✓ Texto importado como contornos
- ✓ Capas con nombre, seleccionables en el diálogo de importación
- ✓ Transformaciones de objetos, grupos y capas
- ✓ Las capas y objetos ocultos se omiten

**Limitaciones:**

- ✗ Solo se importa la primera página del dibujo; las demás se notifican
- ✗ Los mapas de bits y los tipos de objeto no admitidos se notifican como advertencias y se omiten
- ✗ Los rellenos, contornos y fuentes incrustadas se ignoran; el texto se dibuja con la fuente
  instalada más parecida, por lo que los glifos pueden diferir de CorelDRAW
- ✗ Los archivos CMX se reconocen pero no se pueden leer

**Cuándo usarlo:**

- Abrir diseños que solo existen como archivo de CorelDRAW
- Trasladar un flujo de trabajo de CorelDRAW a Rayforge

---

## Importación PDF

Los archivos PDF pueden contener gráficos vectoriales, imágenes de mapa de bits, o ambos.

### Importación directa de vectores

Al importar un PDF que contiene trazados vectoriales, Rayforge puede importarlos directamente, igual
que archivos SVG o DXF. Esto proporciona geometría limpia y escalable sin pérdida de calidad por
rasterización.

Si el PDF contiene capas, Rayforge las detecta y permite seleccionar cuáles importar. Cada capa se
convierte en un flujo de trabajo separado con sus piezas en tu documento. Esto funciona de la misma
manera que la importación de capas SVG: habilita o deshabilita capas individuales en el diálogo de
importación antes de importar.

Esto es especialmente útil para PDF exportados desde software de diseño como Illustrator o Inkscape,
donde los trazados vectoriales son limpios y están bien organizados.

### Texto

El texto se importa como contornos de glifos, por lo que se corta y graba como el resto del dibujo.
Rayforge usa la fuente incrustada en el PDF cuando existe; de lo contrario sustituye la fuente del
sistema más cercana. Se omiten las fuentes Type3, la escritura vertical y las fuentes que usan un
CMap distinto de Identity. Cuando no se puede usar un glifo de una fuente incrustada, Rayforge lo
indica en las advertencias de importación y dibuja el sustituto del sistema.

### Alternativa: Renderizar y trazar

Para PDF que no contienen datos vectoriales utilizables — documentos escaneados, fotos incrustadas,
o PDF donde el texto no se ha convertido a contornos — Rayforge puede recurrir a renderizar el PDF
como imagen y trazarlo. Esto funciona igual que la importación de imágenes de mapa de bits.

### Consejos para importación PDF

**Mejores resultados:**

1. **Usar PDF vectoriales**: Los PDF creados desde software vectorial (Illustrator, Inkscape)
   producen los resultados más limpios con importación directa.

2. **Verificar capas**: Si tu PDF tiene capas, las verás listadas en el diálogo de importación.
   Selecciona solo las capas que necesites.

3. **Para documentos con texto**: Exporta como SVG con fuentes convertidas a trazados para la mejor
   calidad, o usa la alternativa de renderizar y trazar.

4. **Usar la vista previa del diálogo de importación**: Ajusta los ajustes de umbral e invertir al
   usar el modo de trazo. La vista previa muestra exactamente cómo se trazará el PDF.

---

## Importación Ruida

Los archivos Ruida (.rd) son archivos de trabajo binarios propietarios utilizados por los
controladores Ruida en muchas máquinas de corte láser. Estos archivos contienen tanto geometría
vectorial como ajustes del láser organizados en capas (colores).

**Después de importar:**

- **Verificar escala** - Comprobar que las dimensiones coinciden con el tamaño esperado
- **Revisar flujos de trabajo** - Asegurar que todas las capas de origen se importaron correctamente
- **Validar trazados** - Confirmar que todos los trazados de corte están presentes

### Limitaciones

- **Importación de solo lectura** - Los archivos Ruida solo pueden importarse, no exportarse
- **Formato binario** - La edición directa de archivos .rd originales no es compatible
- **Funciones propietarias** - Algunas funciones avanzadas de Ruida pueden no ser totalmente
  compatibles

---

## Importación LightBurn

Los archivos LightBurn (.lbrn / .lbrn2) son archivos de proyecto propietarios utilizados por el
software de corte láser LightBurn. Almacenan geometría vectorial organizada en capas de colores con
configuraciones láser ajustables.

**Después de la importación:**

- **Revisar flujos de trabajo** — Las capas de LightBurn se asignan a flujos de trabajo con nombres
  correspondientes
- **Verificar configuraciones láser** — Los ajustes de potencia, velocidad y pasadas de las capas de
  LightBurn se conservan
- **Validar trazados** — Confirmar que todos los trazados de corte están presentes y correctamente
  posicionados

### Grupos

Los grupos del proyecto llegan como grupos a Rayforge, de modo que una unidad que organizó en
LightBurn se puede mover, escalar o eliminar como un todo. Un grupo se convierte en un grupo del
documento que contiene una pieza por cada capa sobre la que dibuja el grupo; la capa en sí sigue
siendo un objeto aparte, y cada pieza hace referencia a la capa de la que proviene. El paso de cada
capa tiene como objetivo el grupo y ejecuta solo la geometría de esa capa, por lo que un grupo que
abarca varias capas sigue cortando cada capa con sus propios ajustes.

Los grupos anidados dentro de otros grupos llegan anidados de la misma forma, por lo que la
estructura que organizó en LightBurn es la estructura que edita en Rayforge. Las formas fuera de
cualquier grupo permanecen como piezas independientes.

### Limitaciones

- **Importación de solo lectura** — Los archivos LightBurn solo pueden importarse, no exportarse
- **Formato binario** — La edición directa de archivos .lbrn originales no es compatible
- **Funciones propietarias** — Algunas funciones avanzadas de LightBurn pueden no ser totalmente
  compatibles

---

## Importación de G-code

G-code (`.gcode`, `.ngc`, `.nc`, `.tap`, `.gc`) se importa solo como geometría. Rayforge lee los
movimientos G0/G1/G2/G3, las unidades G20/G21 y los modos de distancia G90/G91, incluidos los arcos
I/J y R. Los movimientos rápidos y los movimientos de avance con velocidad del husillo cero se
tratan como desplazamientos, para que las pasadas de relleno y la sobreexploración de LightBurn no
se conviertan en líneas de corte. El avance, la potencia, el husillo y el refrigerante se ignoran y
el archivo llega como un solo flujo de trabajo.

**Después de la importación:**

- **Asignar operaciones** — Elige tú mismo los ajustes de corte o grabado; no se leen del archivo
- **Comprobar la escala** — Verifica que las dimensiones coincidan con el sistema de coordenadas de
  la máquina
- **Revisar las instrucciones omitidas** — Una notificación enumera las instrucciones que Rayforge
  no pudo aplicar

### Limitaciones

- **Sin ajustes de láser** — La velocidad y la potencia no se importan
- **Los desplazamientos se excluyen** — Solo los movimientos de corte se convierten en geometría
- **Instrucciones no compatibles** — Se omiten los ciclos fijos, la compensación de herramienta, las
  subrutinas y los planos que no son XY

---

## Importación de Illustrator y EPS

Los archivos de Illustrator guardados con compatibilidad con PDF, lo predeterminado desde
Illustrator 9, se importan igual que los archivos PDF, con la misma selección de capas y las mismas
opciones de trazo.

Los archivos EPS, PostScript y los de Illustrator más antiguos se convierten primero a PDF con
Ghostscript. Instala Ghostscript si el diálogo de importación indica que falta. Si no puedes
instalarlo, exporta el diseño como PDF o SVG desde el programa que lo creó.

---

## Importación de imágenes de mapa de bits (PNG, JPG, BMP, GIF, TIFF, WebP)

Las imágenes de mapa de bits se **trazan** para crear trazados vectoriales utilizando el diálogo de
importación.

### Proceso de trazado en el diálogo

**Cómo funciona:**

1. **Imagen cargada** en el diálogo de importación
2. **Vista previa en tiempo real** muestra el resultado del trazado
3. **Ajustes de trazado** pueden modificarse en tiempo real
4. **Trazados vectoriales creados** a partir de los bordes trazados
5. **Trazados añadidos** al documento como piezas de trabajo al importar

### Configuración de trazado en el diálogo

El diálogo de importación proporciona estos parámetros ajustables:

| Parámetro             | Descripción          | Efecto                                                     |
| --------------------- | -------------------- | ---------------------------------------------------------- |
| **Umbral automático** | Detección automática | Al habilitarse, encuentra automáticamente el umbral óptimo |
| **Umbral**            | Corte blanco/negro   | Menor = más detalle, mayor = más simple                    |
| **Invertir**          | Invertir colores     | Traza objetos claros sobre fondo oscuro                    |

**Los ajustes predeterminados** funcionan bien para la mayoría de las imágenes. El diálogo muestra
una vista previa en tiempo real que se actualiza al ajustar estos parámetros, permitiéndote afinar
el trazado antes de importar.

### Preparar imágenes para trazado

**Para obtener los mejores resultados:**

1. **Alto contraste:**
   - Ajustar brillo/contraste en un editor de imágenes
   - Distinción clara entre primer plano y fondo

2. **Fondo limpio:**
   - Eliminar ruido y artefactos
   - Fondo blanco sólido o transparente

3. **Resolución adecuada:**
   - 300-500 PPP para fotos
   - Demasiado alta = trazado lento, demasiado baja = mala calidad

4. **Recortar al contenido:**
   - Eliminar bordes innecesarios
   - Enfocarse en el área a grabar/cortar

5. **Convertir a blanco y negro:**
   - Para corte: blanco y negro puro
   - Para grabado: escala de grises es aceptable

**Herramientas de edición de imágenes:**

- GIMP (gratuito)
- Photoshop
- Krita (gratuito)
- Paint.NET (gratuito, Windows)

### Calidad del trazado

**Buenos candidatos para trazo:**

- Logos con bordes definidos
- Imágenes de alto contraste
- Arte lineal y dibujos
- Texto (aunque es mejor como vector)

**Malos candidatos para trazo:**

- Imágenes de baja resolución
- Fotos con bordes suaves
- Imágenes con degradados
- Fotos muy detalladas o complejas

---

## Páginas relacionadas

- [Formatos admitidos](formats) - Especificaciones detalladas de formatos
- [Exportar G-code](exporting) - Opciones de salida
- [Inicio rápido](../getting-started/quick-start.md) - Tutorial de primera importación
- [Reglas de color](../application-settings/color-rules.md) - Asigna los colores SVG a tipos de paso
  al importar
