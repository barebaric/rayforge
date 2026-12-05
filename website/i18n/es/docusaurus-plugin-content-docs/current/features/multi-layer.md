---
description:
  "Organiza un documento de Rayforge en piezas, configuraciones y flujos de trabajo. Controla el
  orden de ejecución, la configuración de la máquina y las piezas sobre las que opera cada paso."
---

# Flujos de trabajo y configuraciones

![Barra lateral del documento](/screenshots/main-standard.webp)

Rayforge organiza un documento en tres tipos de elementos:

- **Piezas** son la geometría que importas o dibujas. Son globales del documento y no pertenecen a
  ninguna configuración.
- **Configuraciones** describen una configuración física de la máquina: el sistema de coordenadas de
  trabajo, el accesorio rotatorio, el material y las piezas de material que puede procesar.
- **Flujos de trabajo** son listas ordenadas de pasos de operación. Cada flujo de trabajo hace
  referencia a una configuración, y cada paso guarda las piezas sobre las que opera.

La barra lateral izquierda los muestra todos en un único árbol. El panel derecho muestra las
propiedades del elemento seleccionado en ese árbol.

## Piezas

La sección **Piezas** lista cada pieza y grupo del documento. Al importar un archivo, su contenido
se añade aquí. La posición de una pieza es independiente de su flujo de trabajo y configuración, así
que puedes moverla en el lienzo sin tocar los ajustes de las operaciones.

Para ejecutar un paso sobre una pieza, asígnala al paso. Cada paso mantiene su propia lista de
piezas, de modo que un flujo de trabajo puede grabar un conjunto de piezas y cortar otro:

- Arrastra una pieza sobre un flujo de trabajo en la sección **Operaciones** para añadirla a todos
  los pasos de ese flujo de trabajo.
- Arrastra una pieza sobre un solo paso para añadirla solo allí.
- Haz clic derecho en una pieza del árbol y elige **Quitar del paso** para sacarla del paso bajo el
  que aparece, o **Eliminar** para quitarla del documento.

Un paso sin piezas no se ejecuta. El lienzo siempre muestra todas las piezas y materiales del
documento, independientemente del flujo de trabajo seleccionado.

## Configuraciones

Una configuración es una configuración física de la máquina. Cada configuración guarda:

- **Sistema de coordenadas (WCS)** — el origen del sistema de coordenadas de trabajo que usan sus
  flujos de trabajo. Cuando se ejecuta un flujo de trabajo, la máquina cambia a este WCS. Déjalo en
  el valor predeterminado para seguir el WCS seleccionado en la barra de herramientas.
- **Accesorio rotatorio** — si la configuración usa un módulo rotatorio, qué módulo y el diámetro
  del objeto. Así se combinan trabajos planos y cilíndricos en un mismo proyecto.
- **Material** — el material asignado al material de la configuración.
- **Materiales** — las piezas de material que esta configuración puede procesar. La configuración
  hace referencia a elementos que viven en el documento.

El botón de marca de una fila de configuración la convierte en la **configuración activa**. El
lienzo, el encuadre y la vista 3D siguen el modo y el WCS de la configuración activa. Una
configuración usada por un flujo de trabajo no se puede eliminar; elimina o reasigna primero ese
flujo de trabajo.

Las configuraciones no afectan el orden de ejecución. Solo eligen qué configuración de máquina usa
un flujo de trabajo.

## Flujos de trabajo

Un flujo de trabajo es una lista ordenada de pasos que se ejecuta de arriba abajo. Lleva:

- **Nombre y color** — el color identifica sus trayectorias en el lienzo y en el árbol.
- **Configuración** — la configuración de máquina con la que se ejecuta el flujo de trabajo.
- **Activado** — si el flujo de trabajo forma parte del trabajo generado. Un flujo de trabajo
  desactivado aparece tachado en el árbol, se oculta del lienzo y de la simulación, y su G-code se
  descarta.
- **Visibilidad** — si sus trayectorias se dibujan en el lienzo. Un flujo de trabajo oculto se
  ejecuta igualmente.
- **Pasos** — las operaciones, en orden de ejecución.
- **Posprocesamiento** — transformadores aplicados a la trayectoria de herramienta combinada del
  flujo de trabajo en coordenadas de máquina.

La sección **Operaciones** lista los flujos de trabajo en el orden global de ejecución. Arrastra un
flujo de trabajo para moverlo en ese orden, y usa el menú contextual para renombrarlo, abrir sus
ajustes, activarlo o desactivarlo, o eliminarlo. El botón **+** de la cabecera de la sección añade
un flujo de trabajo con el siguiente color de la paleta; la muestra de color de al lado te permite
elegir primero un color personalizado.

### Estructuras de los flujos de trabajo

La estructura de un flujo de trabajo decide en qué orden la máquina hace su trabajo. **Orden de
ejecución** en los ajustes del flujo de trabajo elige entre cuatro:

- **Por paso** — cada paso se ejecuta para las piezas que nombra, antes de que empiece el siguiente.
  Es la opción predeterminada y sigue funcionando como siempre.
- **Por pieza** — cada pieza se termina antes de que empiece la siguiente, ejecutando los pasos que
  la nombran.
- **Por paso, piezas compartidas** — una sola lista de piezas para todo el flujo de trabajo, y cada
  paso se ejecuta para todas ellas antes de que empiece el siguiente.
- **Por pieza, piezas compartidas** — una sola lista de piezas para todo el flujo de trabajo, y cada
  pieza pasa por todos los pasos antes de que empiece la siguiente.

Las dos estructuras compartidas mantienen una única lista de piezas en el flujo de trabajo, así que
editar las piezas de un paso edita la lista de todos los pasos. Las otras dos permiten que cada paso
nombre sus propias piezas, de modo que un paso puede cubrir tres piezas y el siguiente una sola.
Elige la estructura que se ajuste a lo que estás haciendo: las piezas de un mismo dibujo que
comparten operaciones encajan con una lista compartida, mientras que las piezas que tienen sus
propias operaciones encajan con piezas por paso.

Convertir un flujo de trabajo a otra estructura conserva sus pasos, piezas, color, configuración e
identidad. El diálogo avisa cuando la conversión cambia aquello para lo que se ejecuta un paso, y la
conversión se deshace en un solo paso.

### Ajustes del flujo de trabajo

Selecciona un flujo de trabajo y abre **Ajustes del flujo de trabajo…** desde su menú contextual, o
haz clic en el botón de ajustes del panel de propiedades del elemento. El diálogo tiene dos
pestañas:

- **Flujo de trabajo** — nombre, configuración, color, estado de activación y la lista de pasos.
  Añade, reordena, renombra y elimina pasos aquí, o abre los ajustes de un paso.
- **Posprocesamiento** — los transformadores aplicados a la trayectoria de herramienta combinada de
  este flujo de trabajo.

![Ajustes del flujo de trabajo](/screenshots/workflow-settings.webp)

El diálogo de ajustes de cada paso contiene el tipo de operación, la potencia del láser, la
velocidad, la asistencia de aire, el ancho del haz y el posprocesamiento del paso. Los valores de
los controles deslizantes son editables: haz clic en un valor junto a un control y escribe el número
exacto.

## Asignación de importación

Al importar un archivo vectorial con capas nombradas, el diálogo de importación ofrece cuatro formas
de convertir las capas de origen en flujos de trabajo:

- **Un flujo de trabajo** — crea un único flujo de trabajo cuyos pasos son las capas de origen, un
  paso por capa, primero las capas de grabado. Es la opción predeterminada.
- **Coincidir con los existentes** — asigna las capas de origen a los flujos de trabajo existentes
  por posición. La primera capa de origen va al primer flujo de trabajo, la segunda al segundo, y
  así sucesivamente.
- **Un flujo de trabajo por capa** — crea un flujo de trabajo por cada capa de origen.
- **Aplanar** — importa todo a un solo flujo de trabajo con una sola pieza.

Con **Un flujo de trabajo**, al lado aparece una opción de **Orden de ejecución**: **Capa por capa**
ejecuta una capa en todo el dibujo antes de la siguiente, y **Pieza por pieza** termina cada pieza
pasando por todas sus capas primero. Pieza por pieza encaja con un archivo que agrupa las capas de
cada pieza, porque así la máquina completa una pieza en lugar de cortar sueltas todas las piezas de
una capa antes de grabar ninguna.

Las demás opciones listan las capas de origen con un interruptor para cada una. Todas las piezas de
una capa de origen permanecen en el mismo flujo de trabajo. Un flujo de trabajo reutilizado conserva
su color existente.

Activa **Agrupar capas importadas** en el diálogo para envolver todas las piezas importadas en un
grupo. El grupo se puede mover, escalar, alinear y voltear como una unidad, y al desagruparlo cada
pieza permanece en su flujo de trabajo. Esto es independiente de los grupos que trae el propio
archivo, que se conservan como grupos anidados y se vuelven a emparejar al recargar el archivo.

## Cambiar la estructura de un flujo de trabajo

**Orden de ejecución** en los ajustes del flujo de trabajo cambia cómo ejecuta su trabajo un flujo
de trabajo existente. La conversión pregunta primero cuando cambia aquello para lo que se ejecuta un
paso, y un solo deshacer recupera la estructura anterior. Consulta
[Flujos de trabajo y configuraciones](#flujos-de-trabajo) para las cuatro estructuras.

## Orden de ejecución y hooks

Los flujos de trabajo se ejecutan en el orden que muestra la sección **Operaciones**. Un hook
**Inicio de capa** se ejecuta antes del primer flujo de trabajo de una ejecución contigua que
comparte una configuración, y **Fin de capa** se ejecuta después del último flujo de trabajo de esa
ejecución. **Inicio de flujo de trabajo** y **Fin de flujo de trabajo** se ejecutan alrededor de
cada flujo de trabajo. Consulta [Macros y hooks](../machine/hooks-macros.md) para los disparadores y
sus variables.

## Migrar proyectos anteriores

Los documentos guardados por una versión anterior de Rayforge se convierten al abrirlos. Cada capa
antigua se convierte en una configuración, sus flujos de trabajo pasan al nivel del documento, y
cada paso conserva las piezas de la capa de la que procede. La capa activa antigua se convierte en
la configuración activa. El documento convertido se guarda con el esquema actual; un documento
escrito por una versión más reciente de Rayforge se abre con un aviso en lugar de fallar en
silencio.

## Páginas relacionadas

- [Ventana principal](../ui/main-window.md) - La barra lateral y el panel de propiedades
- [Operaciones](./operations/contour.md) - Tipos de operación para los pasos
- [Macros y hooks](../machine/hooks-macros.md) - Disparadores de flujo de trabajo y capa
- [Rotativo](../machine/rotary.md) - Modo rotatorio por configuración
- [Sistemas de coordenadas](../general-info/coordinate-systems.md) - WCS por configuración
- [Vista previa 3D](../ui/3d-preview.md) - Visualizar el trabajo
