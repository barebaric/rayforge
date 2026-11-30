---
description:
  "Sondea la superficie de trabajo de tu láser en una cuadrícula y compensa automáticamente una cama
  irregular. Mantiene el punto focal sobre el material en camas grandes u onduladas."
---

# Malla de la cama

Las superficies de trabajo grandes rara vez son perfectamente planas. Cuando la altura de la cama
varía más que la profundidad de enfoque de tu láser, los cortes resultan inconsistentes a lo largo
del material. La función de malla de la cama mide la altura de la superficie en una cuadrícula y
compensa el eje Z del trayecto para que el punto de enfoque siga la superficie real.

![Malla de la cama](/screenshots/machine-settings-bed-mesh.webp)

## Requisitos

La malla de la cama necesita una máquina con eje Z y un controlador que admita sondeo (GRBL, Marlin,
Smoothie y OctoPrint actualmente). La página **Malla de la cama** solo aparece en **Ajustes →
Máquina** cuando se cumplen ambas condiciones. Está situada después de la página de Dispositivo.

## Sondar la cama

Abre **Ajustes → Máquina** y navega a la página **Malla de la cama**.

1. **Cuadrícula de sondeo**: Define el área a sondar (origen X/Y, ancho, alto) y la densidad de la
   cuadrícula (columnas y filas). La página muestra el número de puntos de sondeo resultante y
   estima la duración. Las cuadrículas más densas siguen la superficie con más precisión, pero
   tardan más.
2. **Sondeo**: Configura la velocidad de sondeo, cuánto puede bajar la cabeza buscando la superficie
   en cada punto (Recorrido máximo) y la altura Z segura para moverse entre puntos. La Z segura es
   una posición, no una distancia; puede ser negativa en máquinas que referencian Z hacia arriba.
3. Pulsa **Iniciar sondeo**. La máquina visita cada punto de la cuadrícula en patrón serpenteante y
   toca la superficie en cada uno; la vista 3D se rellena en vivo a medida que llegan los
   resultados. Puedes detener la ejecución en cualquier momento; la malla solo se guarda cuando la
   cuadrícula completa termina.

La malla se guarda con el perfil de la máquina y se muestra como una superficie 3D coloreada: las
zonas azules son más bajas y las rojas más altas. Usa el botón **Eliminar malla** para borrarla si
ya no quieres compensación de altura.

:::note Durante el sondeo la cabeza se mueve por toda el área de la cuadrícula. Despeja la cama de
objetos que puedan bloquear el sensor y asegúrate de que tu punta de sondeo (o la retícula del
láser) pueda alcanzar la superficie en cada punto de la cuadrícula. :::

## Aplicar la malla

Sondear solo registra el mapa de altura; aplicarlo se controla por trabajo:

- **Aplicar a los trabajos por defecto**: Activa este interruptor en la página Malla de la cama para
  compensar el eje Z de cada trabajo en esta máquina.
- **Anulación por flujo de trabajo**: En los ajustes de un flujo de trabajo (**Ajustes del flujo de
  trabajo…** → Posprocesamiento), el valor por defecto de la máquina aparece con las acciones
  **Personalizar** y **Desactivar**. Personalizar copia la corrección al flujo de trabajo, donde
  puedes ajustar el **desfase de enfoque** (cuánto por encima de la superficie sondeada debe estar
  el punto de enfoque); desactivar apaga la corrección solo para ese flujo de trabajo. Al eliminar
  la entrada del flujo de trabajo se vuelve al valor por defecto de la máquina.
- **Subdividir en las líneas de la cuadrícula**: Activa esta opción para dividir los cortes rectos
  en las líneas de la cuadrícula, de modo que Z siga la cama entre los puntos de sondeo. Genera más
  comandos, sobre todo al grabar imágenes rasterizadas.

La corrección se aplica por igual a los movimientos de corte y de desplazamiento, y los arcos siguen
siendo arcos (se vuelven helicoidales). Se ejecuta sobre el trayecto final en coordenadas de máquina
y tiene en cuenta el desfase Z del sistema de coordenadas de trabajo activo, de modo que un trabajo
en Z 0 sigue la altura de la cama más el desfase de enfoque en lugar de la Z de máquina sondeada.

Si el postscript de tu máquina vuelve al origen, añade una elevación en Z antes de ese movimiento
(por ejemplo `G0 Z0`, con una altura segura para tu máquina) para que la cabeza no vuelva al origen
a la altura del último corte.

---

## Páginas relacionadas## Páginas relacionadas

- [Ajustes de hardware](hardware) - Dimensiones de la máquina y configuración de ejes
- [Ajustes del dispositivo](device) - Conexión y opciones del controlador
- [Vista 3D](../ui/3d-preview.md) - Visualización 3D del trayecto
