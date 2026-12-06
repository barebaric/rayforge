# Herramientas del Lienzo

El lienzo proporciona un conjunto completo de herramientas para manipular diseños, medir y preparar
tus trabajos láser.

## Herramienta de Selección

Selecciona, mueve y transforma objetos en el lienzo.

**Uso:**

- Clic para seleccionar un solo objeto
- <kbd>ctrl</kbd> + clic para seleccionar múltiples objetos
- Arrastrar para crear caja de selección
- Clic y arrastrar objetos seleccionados para mover

**Teclas Modificadoras Durante el Arrastre:**

Mantener teclas modificadoras mientras arrastras cambia el comportamiento:

- <kbd>ctrl</kbd> mientras **mueves**: Ajusta el objeto a la cuadrícula de 5mm, facilitando la
  alineación precisa
- <kbd>ctrl</kbd> mientras **rotas**: Ajusta la rotación en incrementos de 5 grados para ángulos
  consistentes
- <kbd>shift</kbd> mientras **escala**: Restringe las proporciones (escala uniforme)
- <kbd>ctrl</kbd> mientras **escala**: Escala desde el centro en lugar del borde opuesto

**Manijas de Transformación:**

- **Manijas de esquina**: Escalar proporcionalmente (mantén <kbd>shift</kbd> para escalar no
  proporcionalmente)
- **Manijas de borde**: Escalar en una dirección
- **Manija de rotación**: Clic una vez en un objeto seleccionado para alternar el modo de rotación,
  luego arrastra para rotar alrededor del punto central

**Atajos de Teclado:**

- <kbd>teclas-flecha</kbd>: Mover objetos seleccionados por 1 unidad
- <kbd>shift+teclas-flecha</kbd>: Mover por 10 unidades
- <kbd>ctrl+d</kbd>: Duplicar selección

## Herramienta de Desplazamiento

Navega por el lienzo sin mover objetos accidentalmente.

**Uso:**

- Clic y arrastrar para desplazar
- Alternativamente, mantén <kbd>espacio</kbd> con cualquier herramienta activa y arrastra

## Herramienta de Zoom

Acércate a áreas específicas de tu diseño.

**Uso:**

- Clic para acercar en un punto
- <kbd>alt</kbd> + clic para alejar
- Clic y arrastrar para zoom a área específica

**Atajos:**

- <kbd>ctrl+"+"</kbd>: Acercar
- <kbd>ctrl+"-"</kbd>: Alejar
- <kbd>ctrl+0</kbd>: Restablecer zoom (ajustar a ventana)
- Rueda del ratón: Acercar/alejar en la posición del cursor

## Herramienta de Medición

Mide distancias y ángulos en el lienzo.

**Uso:**

- Clic en punto inicial
- Clic en punto final para completar la medición
- La medición se muestra en las unidades actuales (mm o pulgadas)

**Funciones:**

- Distancia entre dos puntos
- Ángulo relativo a la horizontal
- Vista previa en tiempo real mientras mides

## Herramientas de Alineación

Alinea y distribuye múltiples objetos.

**Opciones de Alineación:**

- Alinear bordes izquierdos
- Alinear bordes derechos
- Alinear bordes superiores
- Alinear bordes inferiores
- Alinear centros horizontales
- Alinear centros verticales

**Opciones de Distribución:**

- Distribuir horizontalmente
- Distribuir verticalmente
- Espaciado igual

**Uso:**

1. Selecciona múltiples objetos
2. Elige la opción de alineación/distribución desde la barra de herramientas o menú Editar
3. Los objetos se alinean/distribuyen inmediatamente

## Cuadrícula y Ajuste

Asiste al posicionamiento preciso con cuadrícula y ajuste.

**Cuadrícula:**

- Alternar: Ver → Mostrar Cuadrícula (<kbd>ctrl+g</kbd>)
- Configurar espaciado en Preferencias
- Solo guía visual (ajuste opcional)

**Ajuste:**

- **Ajustar a Cuadrícula**: Alinear objetos a puntos de cuadrícula
- **Ajustar a Objetos**: Alinear a bordes de otros objetos
- **Ajustar al Origen**: Alinear al origen de la máquina (0,0)

Alternar ajuste: Ver → Ajustar (<kbd>ctrl+shift+g</kbd>)

## Transformación de Objetos

Transforma objetos numéricamente para precisión.

**Accesible vía Panel de Propiedades:**

- **Posición (X, Y)**: Coordenadas exactas
- **Tamaño (W, H)**: Dimensiones exactas
- **Rotación**: Grados desde la horizontal
- **Escala**: Porcentaje del tamaño original

## Operaciones Booleanas

Combina o sustrae formas:

- **Unión**: Fusionar formas superpuestas
- **Diferencia**: Sustraer una forma de otra
- **Intersección**: Mantener solo áreas superpuestas
- **Exclusión**: Eliminar áreas superpuestas

**Uso:**

1. Selecciona dos o más objetos vectoriales
2. Elige la operación booleana del menú Editar
3. El resultado reemplaza los objetos seleccionados

## Consejos para Uso Eficiente del Lienzo

1. **Usa atajos de teclado**: Mucho más rápido que hacer clic en la barra de herramientas
2. **Domina desplazar y zoom**: Esencial para diseños grandes o detallados
3. **Ajusta a cuadrícula**: Acelera la alineación para diseños rectangulares
4. **Mide primero**: Verifica dimensiones antes de generar código G
5. **Agrupa objetos relacionados**: Más fácil de mover y organizar (<kbd>ctrl+g</kbd> para agrupar)

El contorno discontinuo de una pieza o de un grupo solo aparece mientras pasas el cursor sobre el
objeto en el lienzo o sobre su fila en el árbol de Piezas.

## Edición de Vectores

Haz doble clic en una pieza de trabajo importada en el lienzo para entrar al modo de edición de
vectores. En este modo, puedes seleccionar y eliminar segmentos de vector individuales de la pieza
de trabajo, y editar sus nodos.

Haz clic en un segmento para seleccionarlo, o arrastra un marco alrededor de varios. Los nodos del
contorno seleccionado aparecen como pequeños cuadrados, y los manejadores de las curvas
seleccionadas como puntos redondos:

- **Arrastra un nodo** para moverlo; los manejadores de curva contiguos se mueven con él. En una
  ruta cerrada, el nodo inicial y el final son un solo nodo.
- **Arrastra un manejador** para cambiar la forma de una curva.
- Haz clic en un nodo y presiona <kbd>Supr</kbd> para eliminarlo; los segmentos de ambos lados se
  unen en uno. Sin ningún nodo seleccionado, <kbd>Supr</kbd> elimina los segmentos seleccionados.
- Apunta a un segmento y presiona <kbd>I</kbd> para insertar un nodo allí.
- Presiona <kbd>C</kbd> para convertir los segmentos seleccionados en curvas, o de nuevo en líneas
  rectas cuando ya son todos curvas.

Cada cambio se puede deshacer. Los bocetos se editan en el diseñador paramétrico.

Para salir del modo de edición de vectores, haz clic fuera de la pieza de trabajo o presiona
<kbd>Escape</kbd>.

Para cerrar huecos, unir piezas abiertas, eliminar rutas duplicadas o separar una pieza de trabajo,
usa las herramientas de [Limpieza de rutas](../features/path-cleanup.md).

---

**Siguiente**: [Vista Previa 3D →](3d-preview)
