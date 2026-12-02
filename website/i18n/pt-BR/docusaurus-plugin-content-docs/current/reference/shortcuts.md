# Atalhos de Teclado

Referência completa de atalhos de teclado no Rayforge.

<!-- prettier-ignore-start -->
:::note[Convenções de Plataforma]
- **Linux/Windows:** Tecla `Ctrl`
- **macOS:** Tecla `Command`
- Documentação usa `Ctrl` - usuários macOS substituam por `Command`
:::
<!-- prettier-ignore-end -->

---

## Operações de Arquivo

| Atalho         | Ação         | Descrição                              |
| -------------- | ------------ | -------------------------------------- |
| `Ctrl+N`       | Novo Esboço  | Criar novo esboço                      |
| `Ctrl+O`       | Abrir        | Abrir projeto existente                |
| `Ctrl+S`       | Salvar       | Salvar projeto atual                   |
| `Ctrl+Shift+S` | Salvar Como  | Salvar projeto como novo arquivo       |
| `Ctrl+I`       | Importar     | Abrir diálogo de importação de arquivo |
| `Ctrl+E`       | Exportar     | Exportar G-code                        |
| `Ctrl+Q`       | Sair         | Sair do Rayforge                       |
| `Ctrl+,`       | Preferências | Abrir diálogo de preferências          |

---

## Editar e Área de Transferência

| Atalho              | Ação                  | Descrição                                   |
| ------------------- | --------------------- | ------------------------------------------- |
| `Ctrl+Z`            | Desfazer              | Desfazer última ação                        |
| `Ctrl+Y`            | Refazer               | Refazer última ação desfeita                |
| `Ctrl+Shift+Z`      | Refazer (alternativo) | Atalho alternativo de refazer               |
| `Ctrl+X`            | Recortar              | Recortar seleção para área de transferência |
| `Ctrl+C`            | Copiar                | Copiar seleção para área de transferência   |
| `Ctrl+V`            | Colar                 | Colar da área de transferência              |
| `Ctrl+A`            | Selecionar Tudo       | Selecionar todos os itens no canvas         |
| `Ctrl+D`            | Duplicar              | Duplicar itens selecionados                 |
| `Delete`            | Remover               | Excluir itens selecionados                  |
| `Ctrl+Shift+Delete` | Limpar                | Limpar todos os itens do documento          |

---

## Visualizar e Exibir

| Atalho         | Ação                  | Descrição                              |
| -------------- | --------------------- | -------------------------------------- |
| `H`            | Alternar Peças        | Mostrar/ocultar visibilidade de peças  |
| `T`            | Alternar Abas         | Mostrar/ocultar abas de fixação        |
| `Ctrl+Alt+C`   | Alternar Câmera       | Mostrar/ocultar sobreposição de câmera |
| `F12`          | Visão 3D              | Alternar janela de pré-visualização 3D |
| `F11`          | Modo Simulação        | Alternar modo simulação                |
| `Ctrl+Shift+T` | Visão de Deslocamento | Alternar visão de deslocamento         |
| `Ctrl+Alt+W`   | Dividir Peça          | Dividir peça de trabalho em partes     |

### Controles de Visão 3D

| Atalho | Ação                 | Descrição                                |
| ------ | -------------------- | ---------------------------------------- |
| `1`    | Visão Superior       | Alternar para visão de cima para baixo   |
| `2`    | Visão Frontal        | Alternar para visão frontal              |
| `3`    | Visão Direita        | Alternar para visão lateral direita      |
| `4`    | Visão Esquerda       | Alternar para visão lateral esquerda     |
| `5`    | Visão Traseira       | Alternar para visão traseira             |
| `7`    | Visão Isométrica     | Alternar para visão isométrica           |
| `P`    | Alternar Perspectiva | Alternar entre perspectiva e ortográfica |

---

## Peças e organização

| Atalho           | Ação                    | Descrição                                                                                            |
| ---------------- | ----------------------- | ---------------------------------------------------------------------------------------------------- |
| `Ctrl+G`         | Agrupar                 | Agrupar itens selecionados                                                                           |
| `Ctrl+U`         | Desagrupar              | Desagrupar grupo selecionado                                                                         |
| `Ctrl+Page Up`   | Mover Camada para Cima  | Mover camada para cima na pilha                                                                      |
| `Ctrl+Page Down` | Mover Camada para Baixo | Mover camada para baixo na pilha                                                                     |
| `Ctrl+Alt+S`     | Adicionar Estoque       | Adicionar item de estoque/material                                                                   |
| `Espaço`         | Alternar visibilidade   | Mostrar/ocultar os itens selecionados na barra lateral (peças, grupos, estoque e fluxos de trabalho) |

O atalho `Espaço` se aplica quando a barra lateral do documento está em foco. Na tela, mantenha
`Espaço` pressionado e arraste para deslocar a visualização.

---

## Abas (Abas de Fixação)

| Atalho       | Ação                           | Descrição                              |
| ------------ | ------------------------------ | -------------------------------------- |
| `Ctrl+Alt+T` | Adicionar Abas (Equidistantes) | Adicionar abas espaçadas uniformemente |
| `T`          | Alternar Visibilidade de Abas  | Mostrar/ocultar sobreposição de abas   |

---

## Alinhamento e Distribuição

### Alinhamento

| Atalho        | Ação             | Descrição                                            |
| ------------- | ---------------- | ---------------------------------------------------- |
| `Shift+Left`  | Alinhar Esquerda | Alinhar itens selecionados à esquerda                |
| `Shift+Right` | Alinhar Direita  | Alinhar itens selecionados à direita                 |
| `Shift+Up`    | Alinhar Superior | Alinhar itens selecionados ao topo                   |
| `Shift+Down`  | Alinhar Inferior | Alinhar itens selecionados à base                    |
| `Shift+Home`  | Alinhar H-Centro | Alinhar itens selecionados horizontalmente ao centro |
| `Shift+End`   | Alinhar V-Centro | Alinhar itens selecionados verticalmente ao centro   |

### Distribuição

| Atalho         | Ação                     | Descrição                                      |
| -------------- | ------------------------ | ---------------------------------------------- |
| `Ctrl+Shift+H` | Espalhar Horizontalmente | Distribuir itens uniformemente horizontalmente |
| `Ctrl+Shift+V` | Espalhar Verticalmente   | Distribuir itens uniformemente verticalmente   |

### Layout

| Atalho       | Ação           | Descrição                   |
| ------------ | -------------- | --------------------------- |
| `Ctrl+Alt+A` | Pixel Perfeito | Encaixar na grade de pixels |

---

## Transformar

| Atalho    | Ação                | Descrição                                   |
| --------- | ------------------- | ------------------------------------------- |
| `Shift+H` | Espelhar Horizontal | Espelhar itens selecionados horizontalmente |
| `Shift+V` | Espelhar Vertical   | Espelhar itens selecionados verticalmente   |

---

## Controle da Máquina

| Atalho      | Ação                     | Descrição                                 |
| ----------- | ------------------------ | ----------------------------------------- |
| `Ctrl+L`    | Painel Inferior          | Alternar visibilidade do painel inferior  |
| `Ctrl+M`    | Modo Mover Cabeça        | Ativar clicar na tela para mover a cabeça |
| `Ctrl+&lt;` | Configurações da Máquina | Abrir diálogo de configurações da máquina |
| `F1`        | Sobre                    | Mostrar diálogo sobre                     |

<!-- prettier-ignore-start -->
:::note[Operações da Máquina]
Operações de controle da máquina (Origem, Enquadrar, Enviar, etc.)
atualmente não têm atalhos padrão mas podem ser acessadas via botões da barra de ferramentas ou
menus.
:::
<!-- prettier-ignore-end -->

---

## Navegação na Tela

### Controles do Mouse

| Entrada                     | Ação             | Descrição                  |
| --------------------------- | ---------------- | -------------------------- |
| **Clique Esquerdo**         | Selecionar       | Selecionar item            |
| **Arrastar Esquerdo**       | Mover            | Mover itens selecionados   |
| **Ctrl+Arrastar Esquerdo**  | Seleção em Caixa | Selecionar múltiplos itens |
| **Arrastar Clique do Meio** | Pan              | Mover a tela               |
| **Roda de Rolagem**         | Zoom             | Zoom para dentro/fora      |
| **Ctrl+Rolagem**            | Zoom de Precisão | Controle de zoom mais fino |

### Teclas de Seta

| Atalho       | Ação            | Descrição                                |
| ------------ | --------------- | ---------------------------------------- |
| `Setas`      | Empurrar        | Mover itens selecionados por 1 unidade   |
| `Shift+Seta` | Empurrão Grande | Mover itens selecionados por 10 unidades |

---

## Editor de Texto (Editor de G-code)

Ao editar G-code ou campos de texto:

| Atalho   | Ação            | Descrição                      |
| -------- | --------------- | ------------------------------ |
| `Ctrl+Z` | Desfazer        | Desfazer edição de texto       |
| `Ctrl+Y` | Refazer         | Refazer edição de texto        |
| `Ctrl+A` | Selecionar Tudo | Selecionar todo texto          |
| `Ctrl+X` | Recortar        | Recortar texto selecionado     |
| `Ctrl+C` | Copiar          | Copiar texto selecionado       |
| `Ctrl+V` | Colar           | Colar texto                    |
| `Ctrl+F` | Localizar       | Localizar texto (se suportado) |

---

## Referência Rápida por Categoria

### Mais Usados (Top 10)

1. `Ctrl+Z` / `Ctrl+Y` - Desfazer/Refazer
2. `Ctrl+C` / `Ctrl+V` - Copiar/Colar
3. `Ctrl+D` - Duplicar
4. `Delete` - Remover
5. `Ctrl+A` - Selecionar Tudo
6. `Ctrl+N` - Novo Esboço
7. `Ctrl+O` - Abrir
8. `Ctrl+S` - Salvar
9. `H` - Alternar Peças
10. `F12` - Visão 3D

### Visualizar e Visualização

- `H` - Ocultar/mostrar peças
- `T` - Ocultar/mostrar abas
- `Ctrl+Alt+C` - Alternar câmera
- `F12` - Visão 3D
- `F11` - Modo simulação
- `Ctrl+Shift+T` - Visão de deslocamento
- `1`, `2`, `3`, `4`, `5`, `7` - Predefinições de visão 3D
- `P` - Alternar perspectiva

### Editar e Transformar

- `Ctrl+Z` / `Ctrl+Y` - Desfazer/Refazer
- `Ctrl+X` / `Ctrl+C` / `Ctrl+V` - Recortar/Copiar/Colar
- `Ctrl+D` - Duplicar
- `Delete` - Remover
- `Shift+H` / `Shift+V` - Espelhar H/V
- `Ctrl+G` / `Ctrl+U` - Agrupar/Desagrupar

### Alinhamento

- `Shift+Teclas de Seta` - Alinhar às bordas
- `Shift+Home` / `Shift+End` - Alinhar ao centro
- `Ctrl+Shift+H` / `Ctrl+Shift+V` - Distribuir
- `Ctrl+Alt+A` - Pixel perfeito

---

## Personalizando Atalhos

<!-- prettier-ignore-start -->
:::note[Atalhos Personalizados]
Atalhos de teclado atualmente são fixos no código. Configuração de
atalhos personalizados pode ser adicionada em versões futuras.
:::
<!-- prettier-ignore-end -->

**Limitações atuais:**

- Atalhos não podem ser alterados sem modificar código fonte
- Sem GUI para personalização de atalhos
- Algumas ações podem não ter atalhos atribuídos

**Solicitação de recurso:** Se você precisa de atalhos personalizados, por favor abra uma issue no
GitHub.

---

## Dicas e Truques

### Dicas de Eficiência

1. **Aprenda os atalhos de edição primeiro** - `Ctrl+Z/Y/C/V/D` são usados constantemente
2. **Use alternâncias de tecla única** - `H`, `T`, `P` para mudanças rápidas de visualização
3. **Atalhos de visão 3D** - `1`, `2`, `7` para troca instantânea de visão
4. **Atalhos de alinhamento** - `Shift+Seta` mais rápido que clicar botões de alinhamento
5. **Modo simulação** - `F11` para verificar rapidamente a execução

### Atalhos de Fluxo de Trabalho

**Ciclo rápido de edição:**

```
1. Novo Esboço (Ctrl+N) ou Abrir (Ctrl+O)
2. Organizar itens (teclas de seta, Shift+Seta para alinhamento)
3. Duplicar peças (Ctrl+D)
4. Verificar em 3D (F12)
5. Simular (F11)
6. Salvar (Ctrl+S) ou Exportar (Ctrl+E)
```

**Posicionamento de precisão:**

```
1. Selecionar item
2. Teclas de seta para empurrões de 1mm
3. Shift+Seta para saltos de 10mm
4. Shift+Home/End para centralizar
```

### Atalhos Ocultos

Alguns atalhos menos conhecidos:

- `Ctrl+,` - Acesso rápido às preferências (padrão no macOS, funciona aqui também)
- `Ctrl+Shift+Z` - Refazer alternativo (para usuários que preferem isso ao Ctrl+Y)
- `Ctrl+Alt+A` - Encaixe pixel-perfeito para colocação precisa
- `Ctrl+Alt+T` - Colocação rápida de abas equidistantes

---

## Diferenças de Plataforma

### Linux

- Usa modificador `Ctrl` padrão
- Todos os atalhos funcionam como documentado
- Atalhos padrão GTK se aplicam em campos de texto

### Windows

- Usa modificador `Ctrl` padrão
- Idêntico aos atalhos Linux
- Teclas específicas do Windows (tecla Win) não são usadas

### macOS

- `Ctrl` mapeia para `⌘ (Command)`
- `Alt` mapeia para `⌥ (Option)`
- Convenções padrão do macOS se aplicam
- `Cmd+Q` para sair (em vez de Ctrl+Q)

---

## Solução de Problemas de Atalhos

### Atalho Não Funciona

**Problemas comuns:**

1. **Foco no elemento errado** - Certifique-se de que tela ou janela principal tem foco, não um
   campo de texto
2. **Aplicação conflitante** - Outro app pode estar interceptando o atalho
3. **Atalho do ambiente de desktop** - Atalhos do sistema podem substituir (ex: Alt+F4)
4. **Numpad vs linha de números** - Use linha de números para atalhos de visão 3D, não numpad

**Soluções:**

- Clique na tela para garantir que tem foco
- Verifique atalhos de teclado do sistema para conflitos
- Tente a ação do menu em vez disso para verificar funcionalidade

### Teclas Modificadoras

**Se Ctrl não funciona:**

- Verifique se Caps Lock está desligado (pode interferir em alguns sistemas)
- Tente Ctrl em ambos lados do teclado
- Verifique configurações de layout de teclado

**Se Alt não funciona:**

- Alguns gerenciadores de janela capturam Alt para arrastar janela
- Tente desabilitar atalhos Alt do gerenciador de janela
- Use itens de menu como alternativa

---

## Folha de Consulta de Atalhos

**Imprima esta referência rápida:**

| Categoria       | Atalho       | Ação                     |
| --------------- | ------------ | ------------------------ |
| **Arquivo**     | Ctrl+N       | Novo Esboço              |
|                 | Ctrl+O       | Abrir                    |
|                 | Ctrl+S       | Salvar                   |
|                 | Ctrl+Shift+S | Salvar Como              |
|                 | Ctrl+I       | Importar                 |
|                 | Ctrl+E       | Exportar                 |
|                 | Ctrl+Q       | Sair                     |
|                 | Ctrl+,       | Preferências             |
| **Editar**      | Ctrl+Z       | Desfazer                 |
|                 | Ctrl+Y       | Refazer                  |
|                 | Ctrl+C       | Copiar                   |
|                 | Ctrl+V       | Colar                    |
|                 | Ctrl+D       | Duplicar                 |
|                 | Delete       | Remover                  |
| **Visualizar**  | H            | Peças                    |
|                 | T            | Abas                     |
|                 | Ctrl+Alt+C   | Câmera                   |
|                 | F12          | Visão 3D                 |
|                 | 1/2/3/4/5/7  | Predefinições de Visão   |
|                 | P            | Perspectiva              |
| **Alinhar**     | Shift+Left   | Alinhar Esquerda         |
|                 | Shift+Right  | Alinhar Direita          |
|                 | Shift+Up     | Alinhar Superior         |
|                 | Shift+Down   | Alinhar Inferior         |
|                 | Shift+Home   | H-Centro                 |
|                 | Shift+End    | V-Centro                 |
| **Simular**     | F11          | Modo                     |
| **Transformar** | Shift+H      | Espelhar H               |
|                 | Shift+V      | Espelhar V               |
|                 | Ctrl+G       | Agrupar                  |
|                 | Ctrl+U       | Desagrupar               |
| **Máquina**     | Ctrl+L       | Painel Inferior          |
|                 | Ctrl+M       | Modo Mover Cabeça        |
|                 | Ctrl+&lt;    | Configurações da Máquina |
|                 | F1           | Sobre                    |

---

## Páginas Relacionadas

- [Janela Principal](../ui/main-window.md) - Visão geral da UI
- [Ferramentas da Tela](../ui/canvas-tools.md) - Interação com a tela
- [Visualização 3D](../ui/3d-preview.md) - Controles de visão 3D
