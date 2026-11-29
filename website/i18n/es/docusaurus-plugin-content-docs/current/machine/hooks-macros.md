# Macros y Hooks

Rayforge proporciona dos potentes funciones de automatización para personalizar tu flujo de trabajo:
**Macros** y **Hooks**. Ambas te permiten inyectar código G personalizado en tus trabajos, pero
sirven propósitos diferentes.

![Ajustes de Hooks y Macros](/screenshots/machine-settings-hooks-macros.webp)

---

## Resumen

| Función    | Propósito                            | Disparador                            | Caso de Uso                                                  |
| ---------- | ------------------------------------ | ------------------------------------- | ------------------------------------------------------------ |
| **Macros** | Fragmentos de código G reutilizables | Ejecución manual                      | Comandos rápidos, patrones de prueba, rutinas personalizadas |
| **Hooks**  | Inyección automática de código G     | Eventos del ciclo de vida del trabajo | Secuencias de inicio, cambios de flujo de trabajo, limpieza  |

---

## Macros

Las macros son **scripts de código G nombrados y reutilizables** que puedes ejecutar manualmente en
cualquier momento.

### ¿Para Qué Sirven las Macros?

Casos de uso comunes de macros:

- **Llevar la máquina al origen** - Enviar `$H` rápidamente
- **Establecer desplazamientos de trabajo** - Almacenar y recuperar posiciones G54/G55
- **Control de asistencia de aire** - Activar/desactivar asistencia de aire
- **Prueba de enfoque** - Ejecutar un patrón de prueba de enfoque rápido
- **Cambios de herramienta personalizados** - Para configuraciones con múltiples láseres
- **Rutinas de emergencia** - Apagado rápido o limpieza de alarma
- **Sondeo de material** - Autoenfoque o medición de altura

### Creando una Macro

1. **Abrir Configuración de Máquina:**
   - Navega a **Configuración → Máquina → Macros**

2. **Añadir una nueva macro:**
   - Haz clic en el botón **"+"**
   - Ingresa un nombre descriptivo (ej., "Llevar Máquina al Origen", "Habilitar Asistencia de Aire")

3. **Escribe tu código G:**
   - Cada línea es un comando de código G separado
   - Los comentarios comienzan con `;` o `(`
   - Se pueden usar variables (ver Sustitución de Variables más abajo)
   - Usa la barra de herramientas sobre el editor para insertar un marcador de posición de variable
     o una referencia `@include(...)` a otra macro

![Editor de macros](/screenshots/machine-settings-hooks-macros-editor.webp)

La ventana emergente de marcadores de posición de variables muestra todas las variables disponibles
en el contexto actual:

![Marcadores de posición de variables](/screenshots/machine-settings-hooks-macros-editor-variables.webp)

4. **Guarda la macro**

5. **Ejecuta la macro:**
   - Desde la lista de macros, haz clic en la macro
   - O asigna un atajo de teclado (si es compatible)

### Ejemplos de Macros

#### Simple: Llevar la Máquina al Origen

**Nombre:** Llevar Máquina al Origen **Código:**

```gcode
$H
; Espera a que el homing se complete
```

**Uso:** Lleva rápidamente la máquina al origen antes de comenzar el trabajo.

---

#### Medio: Establecer Desplazamiento de Trabajo

**Nombre:** Establecer G54 a la Posición Actual **Código:**

```gcode
G10 L20 P1 X0 Y0
; Establece el origen del sistema de coordenadas de trabajo G54 a la posición actual
```

**Uso:** Marca la posición actual del láser como el origen del trabajo.

---

#### Avanzado: Cuadrícula de Prueba de Enfoque

**Nombre:** Prueba de Enfoque de 9 Puntos **Código:**

```gcode
; Cuadrícula de 9 puntos para encontrar el enfoque óptimo
G21  ; Milímetros
G90  ; Posicionamiento absoluto
G0 X10 Y10
M3 S1000
G4 P0.1
M5
G0 X20 Y10
M3 S1000
G4 P0.1
M5
; ... (repetir para los puntos restantes)
```

**Uso:** Prueba rápidamente el enfoque en diferentes posiciones de la cama.

---

## Hooks

Los Hooks son **inyecciones automáticas de código G** activadas por eventos específicos durante la
ejecución del trabajo.

### Disparadores de Hooks

Rayforge soporta estos disparadores de hooks:

| Disparador                     | Cuándo se Ejecuta                                                     | Usos Comunes                                      |
| ------------------------------ | --------------------------------------------------------------------- | ------------------------------------------------- |
| **Inicio de Capa**             | Antes del primer flujo de trabajo de una ejecución de configuración   | Cambio de herramienta, verificar WCS, comentarios |
| **Fin de Capa**                | Después del último flujo de trabajo de una ejecución de configuración | Notificación de progreso, pausa                   |
| **Inicio de Flujo de Trabajo** | Antes de procesar cada flujo de trabajo                               | Ajuste de potencia, comentarios                   |
| **Fin de Flujo de Trabajo**    | Después de procesar cada flujo de trabajo                             | Notificación de progreso, pausa                   |
| **Inicio de Pieza**            | Antes de procesar cada pieza                                          | Numeración de partes, marcas de alineación        |
| **Fin de Pieza**               | Después de procesar cada pieza                                        | Enfriamiento, pausa de inspección                 |

Una **capa** es una ejecución contigua de flujos de trabajo que comparten una configuración
(material, colocación de piezas, WCS, rotativo). Los hooks de capa se ejecutan una vez alrededor de
esa ejecución; los hooks de flujo de trabajo se ejecutan para cada flujo de trabajo. Consulta
[Flujos de trabajo y configuraciones](../features/multi-layer.md) para saber cómo agrupan las
configuraciones.

<!-- prettier-ignore-start -->
:::note[Código G a Nivel de Trabajo]
El código G de inicio y fin de trabajo se configura a través de
los ajustes de preámbulo y postscript del dialecto, no mediante hooks. Ver
[Ajustes de Código G](gcode) para detalles.
:::
<!-- prettier-ignore-end -->

### Creando un Hook

1. **Abrir Configuración de Máquina:**
   - Navega a **Configuración → Máquina → Hooks**

2. **Seleccionar un disparador:**
   - Elige el evento cuando este hook debe ejecutarse

3. **Escribe tu código G:**
   - El código del hook se inyecta en el punto del disparador
   - Usa variables para valores dinámicos (ver más abajo)

4. **Habilitar/deshabilitar:**
   - Activa/desactiva hooks sin eliminarlos

### Ejemplos de Hooks

#### Inicio de Capa: Añadir Comentario

**Disparador:** Inicio de Capa **Código:**

```gcode
; Iniciando ejecución de configuración: {layer.name}
```

**Propósito:** Hace el código G más legible para depuración.

---

#### Inicio de Flujo de Trabajo: Añadir Comentario

**Disparador:** Inicio de Flujo de Trabajo **Código:**

```gcode
; Configuración {layer.name}: flujo de trabajo {workflow.name}
```

**Propósito:** Separa los flujos de trabajo de una ejecución de configuración en el código G.

---

#### Inicio de Pieza: Numeración de Partes

**Disparador:** Inicio de Pieza **Código:**

```gcode
; Parte: {workpiece.name}
; Contador: {workpiece.counter}
```

**Propósito:** Rastrea el progreso en trabajos de múltiples partes.

---

### Orden de Ejecución de Hooks

Para un trabajo con dos ejecuciones de configuración (capas); la primera contiene dos flujos de
trabajo y la segunda uno:

```
  [Hook Inicio de Capa] (Capa 1)
    [Hook Inicio de Flujo de Trabajo] (Corte)
      [Hook Inicio de Pieza] (Pieza 1)
         ... código G de pieza 1 ...
      [Hook Fin de Pieza] (Pieza 1)
      [Hook Inicio de Pieza] (Pieza 2)
         ... código G de pieza 2 ...
      [Hook Fin de Pieza] (Pieza 2)
    [Hook Fin de Flujo de Trabajo] (Corte)
    [Hook Inicio de Flujo de Trabajo] (Grabado)
      [Hook Inicio de Pieza] (Pieza 1)
         ... código G de pieza 1 ...
      [Hook Fin de Pieza] (Pieza 1)
    [Hook Fin de Flujo de Trabajo] (Grabado)
  [Hook Fin de Capa] (Capa 1)
  [Hook Inicio de Capa] (Capa 2)
    [Hook Inicio de Flujo de Trabajo] (Corte)
      [Hook Inicio de Pieza] (Pieza 3)
         ... código G de pieza 3 ...
      [Hook Fin de Pieza] (Pieza 3)
    [Hook Fin de Flujo de Trabajo] (Corte)
  [Hook Fin de Capa] (Capa 2)
```

---

## Sustitución de Variables

Tanto las macros como los hooks soportan **sustitución de variables** para inyectar valores
dinámicos.

### Variables Disponibles

Las variables usan la sintaxis `{name}` con rutas con puntos y se reemplazan durante la generación
del código G. Los nombres que Rayforge no conoce se dejan sin cambios en la salida, de modo que un
error tipográfico se ve en el código G generado.

**Variables a nivel de trabajo:**

| Variable           | Descripción                          | Valor de Ejemplo |
| ------------------ | ------------------------------------ | ---------------- |
| `{doc.name}`       | Nombre del documento actual          | "test-job"       |
| `{counter}`        | Valor del contador para este trabajo | 7                |
| `{job.counter}`    | Alias de `{counter}`                 | 7                |
| `{job.extents[0]}` | X mínimo de todo el trabajo          | -50.0            |
| `{job.extents[1]}` | Y mínimo de todo el trabajo          | -30.0            |
| `{job.extents[2]}` | X máximo de todo el trabajo          | 50.0             |
| `{job.extents[3]}` | Y máximo de todo el trabajo          | 30.0             |

**Variables de configuración y flujo de trabajo:**

| Variable          | Descripción                                          | Valor de Ejemplo   |
| ----------------- | ---------------------------------------------------- | ------------------ |
| `{layer.name}`    | Nombre de la configuración cuya ejecución se procesa | "Config. rotativa" |
| `{workflow.name}` | Nombre del flujo de trabajo actual                   | "Corte"            |
| `{wcs_offset[0]}` | Desplazamiento X del WCS efectivo del flujo          | 10.0               |
| `{wcs_offset[1]}` | Desplazamiento Y del WCS efectivo del flujo          | 0.0                |
| `{wcs_offset[2]}` | Desplazamiento Z del WCS efectivo del flujo          | 0.0                |

**Variables a nivel de pieza:**

| Variable              | Descripción                        | Valor de Ejemplo |
| --------------------- | ---------------------------------- | ---------------- |
| `{workpiece.name}`    | Nombre de la pieza                 | "Círculo 1"      |
| `{workpiece.counter}` | Valor del contador para esta pieza | 7                |
| `{workpiece.pos[0]}`  | Posición X de la pieza             | 10.0             |
| `{workpiece.pos[1]}`  | Posición Y de la pieza             | 20.0             |
| `{workpiece.size[0]}` | Ancho de la pieza                  | 40.0             |
| `{workpiece.size[1]}` | Alto de la pieza                   | 25.0             |

**Variables de máquina:**

| Variable                    | Descripción                    | Valor de Ejemplo |
| --------------------------- | ------------------------------ | ---------------- |
| `{machine.name}`            | Nombre del perfil de máquina   | "Mi K40"         |
| `{machine.active_wcs}`      | Sistema de coordenadas activo  | "G54"            |
| `{machine.axis_extents[0]}` | Ancho del área de trabajo (mm) | 300              |
| `{machine.axis_extents[1]}` | Alto del área de trabajo (mm)  | 200              |

### Ejemplo: Notificación de Progreso

**Hook:** Inicio de Flujo de Trabajo **Código:**

```gcode
; ========================================
; Configuración {layer.name}: {workflow.name}
; Trabajo: {doc.name}
; ========================================
```

**Resultado en código G:**

```gcode
; ========================================
; Configuración Config. de corte: Corte
; Trabajo: test-project
; ========================================
```

---

## Casos de Uso Avanzados

### Configuración Multi-Herramienta

Para máquinas con múltiples láseres o herramientas:

**Hook:** Inicio de Pieza **Código:**

```gcode
; Seleccionar herramienta para pieza {workpiece.name}
T{tool_number}  ; Comando de cambio de herramienta (si es compatible)
G4 P1           ; Esperar cambio de herramienta
```

### Pausas Condicionales

Añade pausas opcionales para inspección:

**Hook:** Fin de Capa **Código:**

```gcode
; M0  ; Descomentar para pausar después de cada capa para inspección
```

### Asistencia de aire en los límites del flujo de trabajo

Inicio y Fin de Flujo de Trabajo se ejecutan para cada flujo de trabajo, mientras que Inicio y Fin
de Capa se ejecutan una vez alrededor de una ejecución de configuración. Usa Inicio y Fin de Flujo
de Trabajo cuando la asistencia de aire deba seguir a cada flujo de trabajo, por ejemplo:

**Hook:** Inicio de Flujo de Trabajo **Código:**

```gcode
M8  ; Asistencia de aire ON para este flujo de trabajo
```

**Hook:** Fin de Flujo de Trabajo **Código:**

```gcode
M9  ; Asistencia de aire OFF después de este flujo de trabajo
```

<!-- prettier-ignore-start -->
:::note[Un bloque de código por disparador]
Un disparador de hook tiene un bloque de código por perfil de máquina, por lo que el mismo código
de Inicio de Flujo de Trabajo se ejecuta para todos los flujos de trabajo. Usa código G condicional
de tu firmware o un perfil de máquina separado cuando el código deba diferir entre flujos de
trabajo.
:::
<!-- prettier-ignore-end -->

---

## Consideraciones de Seguridad

<!-- prettier-ignore-start -->
:::danger[Prueba Antes de Producción]
Siempre prueba macros y hooks en **modo simulación** o con el
láser **deshabilitado** antes de ejecutar en trabajos reales. El código G configurado
incorrectamente puede:

- Hacer que la máquina choque contra los límites
- Disparar el láser inesperadamente
- Dañar materiales o equipos
:::
<!-- prettier-ignore-end -->

**Lista de verificación de seguridad:**

- [ ] Las macros incluyen límites de velocidad de avance (`F` parámetro)
- [ ] Las macros verifican los límites de posición
- [ ] Probado en simulación o con láser deshabilitado

---

## Páginas Relacionadas

- [Ajustes de Dispositivo](device) - Referencia de comandos GRBL
- [Dialectos de Código G](../reference/gcode-dialects.md) - Compatibilidad de código G
- [Ajustes Generales](general) - Configuración de máquina
- [Flujos de trabajo y configuraciones](../features/multi-layer.md) - Usando hooks con flujos de
  trabajo

## Variables del contador de trabajos

Además de las variables anteriores, están disponibles el contador de trabajos y el contador de la
pieza actual:

| Variable              | Descripción                             | Ejemplo |
| --------------------- | --------------------------------------- | ------- |
| `{counter}`           | Valor con el que empieza el trabajo     | 7       |
| `{workpiece.counter}` | Valor del contador para la pieza actual | 7       |

Las especificaciones de formato también funcionan: `{counter:04d}` produce `0007`. Consulta
[Contador de trabajos](../features/job-counter.md).
