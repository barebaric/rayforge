# Ventana Principal

La ventana principal de Rayforge es tu espacio de trabajo principal para crear y gestionar trabajos
láser.

## Diseño de la Ventana

![Ventana Principal](/screenshots/main-standard.webp)

### 1. Barra de Menú

Accede a todas las funciones de Rayforge a través de menús organizados:

- **Archivo**: Abrir, guardar, importar, exportar y archivos recientes
- **Editar**: Deshacer, rehacer, copiar, pegar, preferencias
- **Ver**: Zoom, cuadrícula, reglas, paneles y modos de vista
- **Objeto**: Añadir, editar y gestionar operaciones
- **Máquina**: Seleccionar y gestionar máquinas; conectar, desplazar, origen, iniciar/detener
  trabajos
- **Ayuda**: Acerca de, Donar, Guardar Registro de Depuración

**Ayuda → Acerca de** (también <kbd>F1</kbd>) muestra la versión de la app, la licencia y enlaces al
proyecto. Su fila **Carpeta de registros de sesión** abre en tu administrador de archivos la carpeta
que contiene los registros de sesiones anteriores, lo cual es útil cuando un mantenedor te pide el
registro de una ejecución anterior.

![Diálogo Acerca de](/screenshots/about-dialog.webp)

### 2. Barra de Herramientas

Acceso rápido a controles usados frecuentemente:

- **Menú desplegable de máquina**: Selecciona tu máquina, ve el estado de conexión y el tiempo
  estimado durante los trabajos
- **Menú desplegable WCS**: Seleccionar el Sistema de Coordenadas de Trabajo activo (G53-G59)
- **Alternar simulación**: Habilitar/deshabilitar el modo de simulación de trabajo
- **Enfocar láser**: Alternar el modo de enfoque del láser
- **Controles de trabajo**: Botones Home, Enmarcar, Enviar, Pausar y Cancelar

El menú desplegable de máquina muestra el estado de conexión de tu máquina y el estado actual (ej.
Idle, Run) directamente en la barra de herramientas. Durante la ejecución del trabajo, también
muestra el tiempo restante estimado.

El menú desplegable WCS te permite cambiar rápidamente entre sistemas de coordenadas. Ver
[Sistemas de Coordenadas de Trabajo](../general-info/coordinate-systems.md) para más información.

Los controles de visibilidad se han movido a botones superpuestos en el lienzo mismo, para que
siempre estén a mano mientras trabajas. En el lienzo 2D estos alternan las imágenes base de las
piezas de trabajo, las pestañas, la transmisión de cámara (cuando una cámara está activada), los
movimientos de desplazamiento y las zonas prohibidas. La [vista 3D](3d-preview) tiene sus propios
controles para la imagen de la pieza de trabajo, el modelo de máquina, la cuadrícula, la subcapa de
operaciones, el material, los movimientos de desplazamiento y las zonas prohibidas. El botón de
zonas prohibidas solo aparece cuando tu máquina tiene al menos una zona prohibida configurada.

### 3. Lienzo

El espacio de trabajo principal donde:

- Importas y organizas diseños
- Previsualizas trayectorias
- Posicionas objetos relativos al origen de la máquina
- Pruebas límites de enmarcado

**Controles del Lienzo:**

- **Desplazar**: Arrastrar clic central o <kbd>espacio</kbd> + arrastrar
- **Zoom**: Rueda del ratón o <kbd>ctrl+"+"</kbd> / <kbd>ctrl+"-"</kbd>
- **Restablecer Vista**: <kbd>ctrl+0</kbd> o Ver → Restablecer Zoom

### 4. Barra lateral del documento

La barra lateral izquierda muestra un único árbol para todo el documento, con cuatro secciones
principales:

- **Material**: todos los materiales del documento.
- **Piezas**: todas las piezas y grupos del documento. Las piezas son globales y no pertenecen a
  ninguna configuración.
- **Configuraciones**: configuraciones de máquina. Cada configuración guarda su WCS, los ajustes de
  rotación y el material que puede procesar. Los flujos de trabajo hacen referencia a una
  configuración; las configuraciones no afectan el orden de ejecución. El botón de marca de una
  configuración la convierte en la configuración activa; el lienzo y el encuadre siguen su modo y
  WCS.
- **Operaciones**: todos los flujos de trabajo en orden global de ejecución, con sus pasos y las
  piezas sobre las que opera cada paso.

Cada encabezado de sección muestra el número de elementos que contiene y un botón **+** que añade
ese tipo de elemento directamente: material, piezas importadas, una configuración o un flujo de
trabajo. Haz doble clic en un material para editar sus propiedades; al añadir una configuración se
abre su diálogo de ajustes, y al añadir un flujo de trabajo también se abre el suyo. Una
configuración usada por un flujo de trabajo no se puede eliminar; elimina primero ese flujo de
trabajo. Las secciones vacías muestran una breve indicación en lugar de filas secundarias. Haz clic
en el encabezado de una sección para plegarla o desplegarla. Los flujos de trabajo y sus pasos
aparecen desplegados de forma predeterminada, de modo que las piezas sobre las que opera cada paso
sean visibles de inmediato; haz clic en el encabezado de un flujo de trabajo o de un paso para
plegarlo o desplegarlo. Arrastra una pieza a un flujo de trabajo para añadirla a todos sus pasos, o
a un paso para añadirla solo allí. Si arrastras una pieza que ya pertenece a un paso sobre otro
paso, se mueve: sobre una pieza de ese paso ocupa su posición, y sobre el encabezado del paso se
añade al final. Suéltala sobre otra pieza de la misma lista para reordenar ambas, o sobre un grupo
para moverla dentro de ese grupo. Una línea marca dónde caerá la pieza, y su sangría indica a qué
lista se une. Los grupos y los flujos de trabajo también se pueden arrastrar para reordenarlos. Haz
clic derecho en una pieza para quitarla de su paso o eliminarla del documento. Haz clic en una pieza
para seleccionarla, haz clic con <kbd>shift</kbd> en otra fila para ampliar la selección a las filas
intermedias, y haz clic con <kbd>ctrl</kbd> en una fila para añadirla o quitarla. Con
<kbd>ctrl</kbd>+<kbd>shift</kbd>-clic añades un intervalo a la selección actual. La selección se
refleja en el lienzo y en el panel de propiedades, por lo que varias piezas se pueden mover,
alinear, distribuir o agrupar juntas. Pulsa <kbd>espacio</kbd> mientras la barra lateral tiene el
foco para mostrar u ocultar los elementos seleccionados. Ocultar una pieza o un grupo quita solo su
imagen del lienzo; las trayectorias de los pasos que la tienen como destino siguen visibles. Cada
paso guarda su propia lista de piezas; un paso sin piezas no se ejecuta para ninguna. El lienzo
muestra todas las piezas y materiales del

El objetivo de un paso también puede ser un grupo en lugar de una pieza suelta. Si arrastras un
grupo sobre un paso o un flujo de trabajo, el grupo se asigna como un solo objetivo en vez de
descomponerse en sus piezas, así que reorganizarlo más tarde mantiene la asignación. El grupo
aparece bajo el paso como una sola fila con el número de piezas que abarca; sus piezas no se listan
allí por separado, porque la asignación es el grupo, y quitar la fila quita el grupo completo de ese
paso. Un objetivo también puede limitarse a una capa de origen; la fila muestra entonces qué capa
del grupo ejecuta el paso, por ejemplo **block1** con **Inside**, de modo que un bloque puede ser un
solo objetivo para varias operaciones. Una pieza cuenta como cubierta cuando un paso la nombra
directamente o cuando está dentro de un grupo que un paso tiene como objetivo; eso decide en el
lienzo y en la vista previa 3D qué flujo de trabajo colorea una pieza.

Los flujos de trabajo y los pasos se colorean, y el color se dibuja como una barra en el borde
derecho de la fila. Los pasos nuevos reciben un color y los flujos de trabajo nuevos no: los pasos
llevan el color, para que dos operaciones de un mismo flujo se distingan sin configurar nada. El
color de un paso tiene prioridad para su trayectoria; sin uno usa el de su flujo de trabajo, y sin
ninguno de los dos se usa el color del láser del cabezal activo. Define o quita un color con la
muestra y su botón de borrar en los ajustes de un paso o de un flujo de trabajo. Mientras no haya
nada definido, la muestra enseña el color del láser, que es con el que se dibujará la trayectoria.
La preferencia **Colores de operación** decide de dónde vienen los colores: con los colores del
láser seleccionados, se ignoran tanto los del paso como los del flujo de trabajo.

### 5. Propiedades del elemento

El panel a la derecha del lienzo muestra las propiedades del elemento seleccionado en la barra
lateral. Cuando seleccionas un flujo de trabajo en la sección **Operaciones**, el panel muestra sus
pasos. Cada paso muestra su nombre, un resumen (ej. potencia y velocidad), y un conmutador
**Activado**, además de botones para ajustes y eliminación. Usa el botón **+** en el título del
panel para añadir un paso. Los pasos se pueden reordenar arrastrando y soltando, y se ejecutan de
arriba abajo. El botón de ajustes del flujo de trabajo abre un diálogo con pestañas para el nombre,
color, configuración, estado de activación, pasos y posprocesamiento del flujo.

#### Ocultar frente a desactivar

El botón del ojo y el conmutador de activación responden a preguntas distintas:

- **Botón del ojo (visibilidad)** oculta un elemento del lienzo y de la vista previa 3D. En una
  pieza o un grupo solo se oculta la imagen de la pieza: las trayectorias de los pasos que la tienen
  como destino siguen en el lienzo, de modo que se puede inspeccionar una operación sin la imagen
  debajo. El ojo de la barra superpuesta del lienzo muestra u oculta todas las imágenes de piezas a
  la vez y deja intactos los ojos individuales. Un flujo de trabajo, una pieza o un paso oculto se
  sigue procesando, y su trayectoria sigue apareciendo en el visor de G-code. Úsalo para
  inspeccionar una operación cada vez sin cambiar lo que hará la máquina.
- **Conmutador de activación** decide si un elemento produce salida. Un paso desactivado se trata
  como si no estuviera: su trayectoria sale del trabajo y del G-code, y deja de dibujarse porque ya
  no queda nada que dibujar. Un flujo de trabajo desactivado se omite por completo. Haz clic derecho
  en un paso para obtener el mismo control como **Desactivar paso**.

Un paso oculto se sigue ejecutando; uno desactivado no. Ambos quitan la trayectoria del lienzo, así
que la barra lateral atenúa el nombre de un paso desactivado.

El stock sigue la misma regla. Haz clic derecho en un stock y elige **Desactivar stock**: un stock
oculto sigue modelándose en el trabajo y sigue delimitando la zona a la que recorta un paso de
recorte, mientras que uno desactivado se queda fuera de ambas cosas. Ocultar es la forma de mirar
las piezas sin el rectángulo de stock estorbando.

![Ajustes del flujo de trabajo](/screenshots/workflow-settings.webp)

Al hacer clic en el botón de ajustes de un paso, se abre un diálogo donde configuras el tipo de
operación, potencia del láser, velocidad de corte, asistencia de aire, ancho del haz y opciones de
postprocesamiento. Los valores de los controles deslizantes son editables — haz clic en un valor
junto a un control deslizante y escribe el número exacto que deseas.

Al seleccionar una pieza de trabajo, material o grupo, se muestran sus propias propiedades, como el
nombre y la posición. El panel se puede mover cuando no se necesita.

### 6. Panel Inferior

El Panel Inferior proporciona pestañas acoplables que se pueden reorganizar arrastrando y dividir en
múltiples columnas. Las pestañas disponibles son:

- **Activos**: Lista elementos de material y bosquejos en tu documento.
- **Consola**: Terminal interactiva para enviar G-code y monitorear la comunicación de la máquina.
- **Visor de G-code**: Muestra el G-code generado con resaltado de sintaxis.
- **Controles**: Controles de desplazamiento para posicionamiento manual y gestión de WCS.
- **Láser**: Controles de enfoque y potencia para el cabezal láser activo.

El tiempo estimado del trabajo se muestra como una superposición en la esquina inferior derecha del
lienzo.

Ver [Panel Inferior](bottom-panel) para información detallada.

## Gestión de Ventanas

### Paneles

Muestra/oculta paneles según sea necesario:

- **Panel Inferior**: Ver → Panel Inferior (<kbd>ctrl+l</kbd>)

### Modo Pantalla Completa

Enfócate en tu trabajo con pantalla completa:

- Entrar: <kbd>f11</kbd> o Ver → Pantalla Completa
- Salir: <kbd>f11</kbd> o <kbd>esc</kbd>

## Personalización

Personaliza la interfaz en **Editar → Ajustes**:

- **Tema**: Claro, oscuro o del sistema
- **Unidades**: Milímetros o pulgadas
- **Cuadrícula**: Mostrar/ocultar y configurar espaciado de cuadrícula
- **Reglas**: Mostrar/ocultar reglas en el lienzo

---

**Páginas Relacionadas:**

- [Sistemas de Coordenadas de Trabajo](../general-info/coordinate-systems.md) - WCS
- [Herramientas del Lienzo](canvas-tools) - Herramientas para manipular diseños
- [Panel Inferior](bottom-panel) - Control manual de máquina, estado y registros
- [Vista Previa 3D](3d-preview) - Visualizar trayectorias en 3D
