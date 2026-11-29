# Macros & Hooks

O Rayforge fornece dois poderosos recursos de automação para personalizar seu fluxo de trabalho:
**Macros** e **Hooks**. Ambos permitem injetar G-code personalizado em seus trabalhos, mas servem a
propósitos diferentes.

![Configurações de Hooks & Macros](/screenshots/machine-settings-hooks-macros.webp)

---

## Visão Geral

| Recurso    | Propósito                        | Gatilho                              | Caso de Uso                                                |
| ---------- | -------------------------------- | ------------------------------------ | ---------------------------------------------------------- |
| **Macros** | Snippets de G-code reutilizáveis | Execução manual                      | Comandos rápidos, padrões de teste, rotinas personalizadas |
| **Hooks**  | Injeção automática de G-code     | Eventos do ciclo de vida do trabalho | Sequências de inicialização, mudanças de camada, limpeza   |

---

## Macros

Macros são **scripts de G-code nomeados e reutilizáveis** que você pode executar manualmente a
qualquer momento.

### Para Que Servem as Macros?

Casos de uso comuns de macros:

- **Levar a máquina à origem** - Enviar `$H` rapidamente
- **Definir deslocamentos de trabalho** - Armazenar e recuperar posições G54/G55
- **Controle de assistência de ar** - Ligar/desligar assistência de ar
- **Teste de foco** - Executar um padrão rápido de teste de foco
- **Trocas de ferramenta personalizadas** - Para configurações multi-laser
- **Rotinas de emergência** - Desligamento rápido ou limpar alarme
- **Sondagem de material** - Auto-foco ou medição de altura

### Criando uma Macro

1. **Abrir Configurações da Máquina:**
   - Navegue até **Configurações → Máquina → Macros**

2. **Adicionar uma nova macro:**
   - Clique no botão **"+"**
   - Digite um nome descritivo (ex: "Home Machine", "Enable Air Assist")

3. **Escreva seu G-code:**
   - Cada linha é um comando G-code separado
   - Comentários começam com `;` ou `(`
   - Variáveis podem ser usadas (veja Substituição de Variáveis abaixo)
   - Use a barra de ferramentas acima do editor para inserir um marcador de posição de variável ou
     uma referência `@include(...)` a outra macro

![Editor de macros](/screenshots/machine-settings-hooks-macros-editor.webp)

O popover de marcadores de posição de variáveis lista todas as variáveis disponíveis no contexto
atual:

![Marcadores de posição de variáveis](/screenshots/machine-settings-hooks-macros-editor-variables.webp)

4. **Salve a macro**

5. **Execute a macro:**
   - Na lista de macros, clique na macro
   - Ou atribua um atalho de teclado (se suportado)

### Exemplos de Macros

#### Simples: Levar a Máquina à Origem

**Nome:** Home Machine **Código:**

```gcode
$H
; Espera o homing completar
```

**Uso:** Rapidamente leva a máquina à origem antes de começar o trabalho.

---

#### Médio: Definir Deslocamento de Trabalho

**Nome:** Set G54 to Current Position **Código:**

```gcode
G10 L20 P1 X0 Y0
; Define a origem do sistema de coordenadas de trabalho G54 para a posição atual
```

**Uso:** Marca a posição atual do laser como a origem do trabalho.

---

#### Avançado: Grade de Teste de Foco

**Nome:** 9-Point Focus Test **Código:**

```gcode
; Grade de 9 pontos para encontrar foco ideal
G21  ; Milímetros
G90  ; Posicionamento absoluto
G0 X10 Y10
M3 S1000
G4 P0.1
M5
G0 X20 Y10
M3 S1000
G4 P0.1
M5
; ... (repetir para os pontos restantes)
```

**Uso:** Testa rapidamente o foco em diferentes posições da mesa.

---

## Hooks

Hooks são **injeções automáticas de G-code** acionadas por eventos específicos durante a execução do
trabalho.

### Gatilhos de Hook

O Rayforge suporta estes gatilhos de hook:

| Gatilho                         | Quando Executa                                                       | Usos Comuns                                          |
| ------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------- |
| **Início da Camada**            | Antes do primeiro fluxo de trabalho de uma sequência de configuração | Troca de ferramenta, verificação de WCS, comentários |
| **Fim da Camada**               | Após o último fluxo de trabalho de uma sequência de configuração     | Notificação de progresso, pausa                      |
| **Início do Fluxo de Trabalho** | Antes de processar cada fluxo de trabalho                            | Ajuste de potência, comentários                      |
| **Fim do Fluxo de Trabalho**    | Após processar cada fluxo de trabalho                                | Notificação de progresso, pausa                      |
| **Início da Peça**              | Antes de processar cada peça                                         | Numeração de peças, marcas de alinhamento            |
| **Fim da Peça**                 | Após processar cada peça                                             | Resfriamento, pausa de inspeção                      |

Uma **camada** é uma sequência contígua de fluxos de trabalho que compartilham uma configuração
(material, posicionamento das peças, WCS, rotativo). Os hooks de camada são executados uma vez ao
redor dessa sequência; os hooks de fluxo de trabalho são executados para cada fluxo de trabalho.
Veja [Fluxos de trabalho e configurações](../features/multi-layer.md) para o agrupamento por
configuração.

<!-- prettier-ignore-start -->
:::note[G-code a Nível de Trabalho]
O G-code de início e fim de trabalho é configurado através das
configurações de preâmbulo e postscript do dialeto, não através de hooks. Veja
[Configurações de G-code](gcode) para detalhes.
:::
<!-- prettier-ignore-end -->

### Criando um Hook

1. **Abrir Configurações da Máquina:**
   - Navegue até **Configurações → Máquina → Hooks**

2. **Selecionar um gatilho:**
   - Escolha o evento quando este hook deve executar

3. **Escreva seu G-code:**
   - O código do hook é injetado no ponto do gatilho
   - Use variáveis para valores dinâmicos (veja abaixo)

4. **Habilitar/desabilitar:**
   - Ative/desative hooks sem excluí-los

### Exemplos de Hooks

#### Início da Camada: Adicionar Comentário

**Gatilho:** Início da Camada **Código:**

```gcode
; Iniciando sequência de configuração: {layer.name}
```

**Propósito:** Torna o G-code mais legível para depuração.

---

#### Início do Fluxo de Trabalho: Adicionar Comentário

**Gatilho:** Início do Fluxo de Trabalho **Código:**

```gcode
; Configuração {layer.name}: fluxo de trabalho {workflow.name}
```

**Propósito:** Separa os fluxos de trabalho de uma sequência de configuração no G-code.

---

#### Início da Peça: Numeração de Peças

**Gatilho:** Início da Peça **Código:**

```gcode
; Peça: {workpiece.name}
; Contador: {workpiece.counter}
```

**Propósito:** Rastreia o progresso em trabalhos com múltiplas peças.

---

### Ordem de Execução dos Hooks

Para um trabalho com duas sequências de configuração (camadas); a primeira contém dois fluxos de
trabalho e a segunda um:

```
  [Hook Início da Camada] (Camada 1)
    [Hook Início do Fluxo de Trabalho] (Corte)
      [Hook Início da Peça] (Peça 1)
         ... G-code da peça 1 ...
      [Hook Fim da Peça] (Peça 1)
      [Hook Início da Peça] (Peça 2)
         ... G-code da peça 2 ...
      [Hook Fim da Peça] (Peça 2)
    [Hook Fim do Fluxo de Trabalho] (Corte)
    [Hook Início do Fluxo de Trabalho] (Gravação)
      [Hook Início da Peça] (Peça 1)
         ... G-code da peça 1 ...
      [Hook Fim da Peça] (Peça 1)
    [Hook Fim do Fluxo de Trabalho] (Gravação)
  [Hook Fim da Camada] (Camada 1)
  [Hook Início da Camada] (Camada 2)
    [Hook Início do Fluxo de Trabalho] (Fluxo da camada 2)
      [Hook Início da Peça] (Peça 3)
         ... G-code da peça 3 ...
      [Hook Fim da Peça] (Peça 3)
    [Hook Fim do Fluxo de Trabalho] (Fluxo da camada 2)
  [Hook Fim da Camada] (Camada 2)
```

---

## Substituição de Variáveis

Tanto macros quanto hooks suportam **substituição de variáveis** para injetar valores dinâmicos.

### Variáveis Disponíveis

Variáveis usam a sintaxe `{nome}` com caminhos pontuados e são substituídas durante a geração do
G-code. Nomes que o Rayforge não conhece permanecem inalterados na saída, então um erro de digitação
fica visível no G-code gerado.

**Variáveis de nível de trabalho:**

| Variável           | Descrição                            | Valor de Exemplo |
| ------------------ | ------------------------------------ | ---------------- |
| `{doc.name}`       | Nome do documento atual              | "test-job"       |
| `{counter}`        | Valor do contador para este trabalho | 7                |
| `{job.counter}`    | Alias de `{counter}`                 | 7                |
| `{job.extents[0]}` | X mínimo de todo o trabalho          | -50.0            |
| `{job.extents[1]}` | Y mínimo de todo o trabalho          | -30.0            |
| `{job.extents[2]}` | X máximo de todo o trabalho          | 50.0             |
| `{job.extents[3]}` | Y máximo de todo o trabalho          | 30.0             |

**Variáveis de configuração e fluxo de trabalho:**

| Variável          | Descrição                                          | Valor de Exemplo   |
| ----------------- | -------------------------------------------------- | ------------------ |
| `{layer.name}`    | Nome da configuração cuja sequência é processada   | "Config. rotativa" |
| `{workflow.name}` | Nome do fluxo de trabalho atual                    | "Corte"            |
| `{wcs_offset[0]}` | Deslocamento X do WCS efetivo do fluxo de trabalho | 10.0               |
| `{wcs_offset[1]}` | Deslocamento Y do WCS efetivo do fluxo de trabalho | 0.0                |
| `{wcs_offset[2]}` | Deslocamento Z do WCS efetivo do fluxo de trabalho | 0.0                |

**Variáveis de nível de peça:**

| Variável              | Descrição                        | Valor de Exemplo |
| --------------------- | -------------------------------- | ---------------- |
| `{workpiece.name}`    | Nome da peça                     | "Círculo 1"      |
| `{workpiece.counter}` | Valor do contador para esta peça | 7                |
| `{workpiece.pos[0]}`  | Posição X da peça                | 10.0             |
| `{workpiece.pos[1]}`  | Posição Y da peça                | 20.0             |
| `{workpiece.size[0]}` | Largura da peça                  | 40.0             |
| `{workpiece.size[1]}` | Altura da peça                   | 25.0             |

**Variáveis da máquina:**

| Variável                    | Descrição                        | Valor de Exemplo |
| --------------------------- | -------------------------------- | ---------------- |
| `{machine.name}`            | Nome do perfil da máquina        | "Minha K40"      |
| `{machine.active_wcs}`      | Sistema de coordenadas ativo     | "G54"            |
| `{machine.axis_extents[0]}` | Largura da área de trabalho (mm) | 300              |
| `{machine.axis_extents[1]}` | Altura da área de trabalho (mm)  | 200              |

### Exemplo: Notificação de Progresso

**Hook:** Início do Fluxo de Trabalho **Código:**

```gcode
; ========================================
; Configuração {layer.name}: {workflow.name}
; Trabalho: {doc.name}
; ========================================
```

**Resultado no G-code:**

```gcode
; ========================================
; Configuração Config. de corte: Corte
; Trabalho: test-project
; ========================================
```

---

## Casos de Uso Avançados

### Configuração Multi-Ferramenta

Para máquinas com múltiplos lasers ou ferramentas:

**Hook:** Início da Peça **Código:**

```gcode
; Selecionar ferramenta para peça {workpiece.name}
T{tool_number}  ; Comando de troca de ferramenta (se suportado)
G4 P1           ; Esperar pela troca de ferramenta
```

### Pausas Condicionais

Adicione pausas opcionais para inspeção:

**Hook:** Fim da Camada **Código:**

```gcode
; M0  ; Descomente para pausar após cada camada para inspeção
```

### Assistência de ar nos limites do fluxo de trabalho

Início e Fim do Fluxo de Trabalho são executados para cada fluxo de trabalho, enquanto Início e Fim
da Camada são executados uma vez ao redor de uma sequência de configuração. Use Início e Fim do
Fluxo de Trabalho quando a assistência de ar deve acompanhar cada fluxo de trabalho, por exemplo:

**Hook:** Início do Fluxo de Trabalho **Código:**

```gcode
M8  ; Assistência de ar LIGADA para este fluxo de trabalho
```

**Hook:** Fim do Fluxo de Trabalho **Código:**

```gcode
M9  ; Assistência de ar DESLIGADA após este fluxo de trabalho
```

<!-- prettier-ignore-start -->
:::note[Um bloco de código por gatilho]
Um gatilho de hook tem um bloco de código por perfil de máquina, então o mesmo código de Início do
Fluxo de Trabalho é executado para todos os fluxos de trabalho. Use o G-code condicional do seu
firmware ou um perfil de máquina separado quando o código precisar diferir entre fluxos de trabalho.
:::
<!-- prettier-ignore-end -->

---

## Considerações de Segurança

<!-- prettier-ignore-start -->
:::danger[Teste Antes da Produção]
Sempre teste macros e hooks no **modo de simulação** ou com o
laser **desabilitado** antes de executar em trabalhos reais. G-code configurado incorretamente pode:

- Colidir a máquina contra os limites
- Disparar o laser inesperadamente
- Danificar materiais ou equipamentos
:::
<!-- prettier-ignore-end -->

**Checklist de segurança:**

- [ ] Macros incluem limites de avanço (parâmetro `F`)
- [ ] Macros verificam limites de posição
- [ ] Testado em simulação ou com laser desabilitado

---

## Páginas Relacionadas

- [Configurações do Dispositivo](device) - Referência de comandos GRBL
- [Dialetos de G-code](../reference/gcode-dialects.md) - Compatibilidade de G-code
- [Configurações Gerais](general) - Configuração da máquina
- [Fluxos de trabalho e configurações](../features/multi-layer.md) - Usando hooks com fluxos de
  trabalho

## Variáveis do contador de trabalhos

Além das variáveis acima, o contador de trabalhos e o contador da peça atual estão disponíveis:

| Variável              | Descrição                           | Exemplo |
| --------------------- | ----------------------------------- | ------- |
| `{counter}`           | Valor com que o trabalho começa     | 7       |
| `{workpiece.counter}` | Valor do contador para a peça atual | 7       |

As especificações de formato também funcionam: `{counter:04d}` produz `0007`. Consulte
[Contador de trabalhos](../features/job-counter.md).
