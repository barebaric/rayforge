---
description:
  "Organize um documento do Rayforge em peças, configurações e fluxos de trabalho. Controle a ordem
  de execução, a configuração da máquina e as peças em que cada passo atua."
---

# Fluxos de trabalho e configurações

![Barra lateral do documento](/screenshots/main-standard.webp)

O Rayforge organiza um documento em três tipos de itens:

- **Peças** são a geometria que você importa ou desenha. Elas são globais do documento e não
  pertencem a uma configuração.
- **Configurações** descrevem uma configuração física da máquina: o sistema de coordenadas de
  trabalho, o acessório rotativo, o material e os itens de material que ela pode processar.
- **Fluxos de trabalho** são listas ordenadas de passos de operação. Cada fluxo de trabalho
  referencia uma configuração, e cada passo guarda as peças em que atua.

A barra lateral esquerda lista todos em uma única árvore. O painel direito mostra as propriedades do
item selecionado nessa árvore.

## Peças

A seção **Peças** lista cada peça e grupo do documento. Importar um arquivo adiciona o conteúdo dele
aqui. A posição de uma peça é independente do seu fluxo de trabalho e configuração, então você pode
movê-la no canvas sem alterar as configurações das operações.

Para executar um passo em uma peça, atribua a peça ao passo. Cada passo mantém sua própria lista de
peças, então um fluxo de trabalho pode gravar um conjunto de peças e cortar outro:

- Arraste uma peça para um fluxo de trabalho na seção **Operações** para adicioná-la a todos os
  passos desse fluxo de trabalho.
- Arraste uma peça para um único passo para adicioná-la apenas ali.
- Clique com o botão direito em uma peça na árvore e escolha **Remover do passo** para retirá-la do
  passo em que aparece, ou **Excluir** para removê-la do documento.

Um passo sem peças não é executado. O canvas sempre mostra todas as peças e materiais do documento,
independentemente do fluxo de trabalho selecionado.

## Configurações

Uma configuração é uma configuração física da máquina. Cada configuração guarda:

- **Sistema de coordenadas (WCS)** — a origem do sistema de coordenadas de trabalho usada pelos seus
  fluxos de trabalho. Quando um fluxo de trabalho é executado, a máquina muda para esse WCS. Deixe
  no padrão para seguir o WCS selecionado na barra de ferramentas.
- **Acessório rotativo** — se a configuração usa um módulo rotativo, qual módulo e o diâmetro do
  objeto. É assim que você mistura trabalho plano e cilíndrico em um projeto.
- **Material** — o material atribuído ao material da configuração.
- **Materiais** — os itens de material que esta configuração pode processar. A configuração
  referencia itens que vivem no documento.

O botão de marca de uma linha de configuração a torna a **configuração ativa**. O canvas, o
enquadramento e a vista 3D seguem o modo e o WCS da configuração ativa. Uma configuração usada por
um fluxo de trabalho não pode ser excluída; exclua ou reatribua primeiro esse fluxo de trabalho.

As configurações não afetam a ordem de execução. Elas apenas escolhem qual configuração de máquina
um fluxo de trabalho usa.

## Fluxos de trabalho

Um fluxo de trabalho é uma lista ordenada de passos executada de cima para baixo. Ele carrega:

- **Nome e cor** — a cor identifica suas trajetórias no canvas e na árvore.
- **Configuração** — a configuração de máquina com que o fluxo de trabalho é executado.
- **Ativado** — se o fluxo de trabalho faz parte do trabalho gerado. Um fluxo de trabalho desativado
  aparece riscado na árvore, é ocultado do canvas e da simulação, e seu G-code é descartado.
- **Visibilidade** — se suas trajetórias são desenhadas no canvas. Um fluxo de trabalho oculto ainda
  é executado.
- **Passos** — as operações, na ordem de execução.
- **Pós-processamento** — transformadores aplicados à trajetória de ferramenta mesclada do fluxo de
  trabalho em coordenadas de máquina.

A seção **Operações** lista os fluxos de trabalho na ordem global de execução. Arraste um fluxo de
trabalho para movê-lo nessa ordem, e use o menu de contexto para renomeá-lo, abrir suas
configurações, ativá-lo ou desativá-lo, ou excluí-lo. O botão **+** no cabeçalho da seção adiciona
um fluxo de trabalho com a próxima cor da paleta; a amostra de cor ao lado permite escolher primeiro
uma cor personalizada.

### Estruturas dos fluxos de trabalho

A estrutura de um fluxo de trabalho decide em que ordem a máquina faz seu trabalho. A **Ordem de
execução** nas configurações do fluxo de trabalho escolhe entre quatro:

- **Por passo** — cada passo é executado para as peças que nomeia, antes de o próximo começar. É o
  padrão e continua funcionando como sempre.
- **Por peça** — cada peça é concluída antes de a próxima começar, executando os passos que a
  nomeiam.
- **Por passo, peças compartilhadas** — uma única lista de peças para todo o fluxo de trabalho, e
  cada passo é executado para todas elas antes de o próximo começar.
- **Por peça, peças compartilhadas** — uma única lista de peças para todo o fluxo de trabalho, e
  cada peça passa por todos os passos antes de a próxima começar.

As duas estruturas compartilhadas mantêm uma única lista de peças no fluxo de trabalho, então editar
as peças de um passo edita a lista de todos os passos. As outras duas deixam cada passo nomear suas
próprias peças, de modo que um passo pode cobrir três peças e o próximo apenas uma. Escolha a
estrutura que combina com o que você está fazendo: peças de um mesmo desenho que compartilham
operações combinam com uma lista compartilhada, enquanto peças que têm suas próprias operações
combinam com alvos por passo.

Converter um fluxo de trabalho para outra estrutura mantém seus passos, peças, cor, configuração e
identidade. O diálogo avisa quando a conversão muda aquilo para que um passo é executado, e a
conversão é desfeita em um único passo.

### Configurações do fluxo de trabalho

Selecione um fluxo de trabalho e abra **Configurações do fluxo de trabalho…** no menu de contexto,
ou clique no botão de configurações no painel de propriedades do item. O diálogo tem duas abas:

- **Fluxo de trabalho** — nome, configuração, cor, estado de ativação e a lista de passos. Adicione,
  reordene, renomeie e exclua passos aqui, ou abra as configurações de um passo.
- **Pós-processamento** — os transformadores aplicados à trajetória de ferramenta mesclada deste
  fluxo de trabalho.

![Configurações do fluxo de trabalho](/screenshots/workflow-settings.webp)

O diálogo de configurações de cada passo contém o tipo de operação, a potência do laser, a
velocidade, a assistência de ar, a largura do feixe e o pós-processamento do passo. Os valores dos
controles deslizantes são editáveis: clique em um valor ao lado de um controle e digite o número
exato.

## Mapeamento de importação

Ao importar um arquivo vetorial com camadas nomeadas, o diálogo de importação oferece quatro formas
de transformar as camadas de origem em fluxos de trabalho:

- **Um fluxo de trabalho** — cria um único fluxo de trabalho cujos passos são as camadas de origem,
  um passo por camada, primeiro as camadas de gravação. É o padrão.
- **Corresponder aos existentes** — corresponde as camadas de origem aos fluxos de trabalho
  existentes por posição. A primeira camada de origem vai para o primeiro fluxo de trabalho, a
  segunda para o segundo, e assim por diante.
- **Um fluxo de trabalho por camada** — cria um fluxo de trabalho para cada camada de origem.
- **Achatar** — importa tudo para um único fluxo de trabalho com uma única peça.

Com **Um fluxo de trabalho**, aparece ao lado uma opção de **Ordem de execução**: **Camada por
camada** executa uma camada em todo o desenho antes da próxima, e **Peça por peça** conclui cada
peça em todas as suas camadas primeiro. Peça por peça combina com um arquivo que agrupa as camadas
de cada peça, porque a máquina então conclui uma peça em vez de cortar soltas todas as peças de uma
camada antes de gravar qualquer uma.

As outras opções listam as camadas de origem com um interruptor para cada uma. Todas as peças de uma
camada de origem permanecem no mesmo fluxo de trabalho. Um fluxo de trabalho reutilizado mantém sua
cor existente.

Ative **Agrupar camadas importadas** no diálogo para envolver todas as peças importadas em um grupo.
O grupo pode ser movido, escalado, alinhado e invertido como uma unidade, e ao desagrupar, cada peça
permanece no seu fluxo de trabalho. Isso é independente dos grupos que o próprio arquivo traz, que
são mantidos como grupos aninhados e correspondidos novamente quando o arquivo é recarregado.

## Alterar a estrutura de um fluxo de trabalho

A **Ordem de execução** nas configurações do fluxo de trabalho muda como um fluxo de trabalho
existente executa seu trabalho. A conversão pergunta primeiro quando muda aquilo para que um passo é
executado, e um único desfazer traz de volta a estrutura antiga. Consulte
[Fluxos de trabalho e configurações](#fluxos-de-trabalho) para as quatro estruturas.

## Ordem de execução e hooks

Os fluxos de trabalho são executados na ordem mostrada na seção **Operações**. Um hook **Início de
camada** é executado antes do primeiro fluxo de trabalho de uma sequência contígua que compartilha
uma configuração, e **Fim de camada** é executado após o último fluxo de trabalho dessa sequência.
**Início de fluxo de trabalho** e **Fim de fluxo de trabalho** são executados ao redor de cada fluxo
de trabalho. Consulte [Macros e hooks](../machine/hooks-macros.md) para os gatilhos e suas
variáveis.

## Migrar projetos antigos

Documentos salvos por uma versão anterior do Rayforge são convertidos ao serem abertos. Cada camada
antiga se torna uma configuração, seus fluxos de trabalho passam para o nível do documento, e cada
passo mantém as peças da camada de origem. A camada ativa antiga se torna a configuração ativa. O
documento convertido é salvo no esquema atual; um documento escrito por uma versão mais recente do
Rayforge abre com um aviso em vez de falhar silenciosamente.

## Páginas relacionadas

- [Janela principal](../ui/main-window.md) - A barra lateral e o painel de propriedades
- [Operações](./operations/contour.md) - Tipos de operação para os passos
- [Macros e hooks](../machine/hooks-macros.md) - Gatilhos de fluxo de trabalho e de camada
- [Rotativo](../machine/rotary.md) - Modo rotativo por configuração
- [Sistemas de coordenadas](../general-info/coordinate-systems.md) - WCS por configuração
- [Visualização 3D](../ui/3d-preview.md) - Visualizar o trabalho
