# Janela Principal

A janela principal do Rayforge é sua área de trabalho principal para criar e gerenciar trabalhos de
laser.

## Layout da Janela

![Janela Principal](/screenshots/main-standard.webp)

### 1. Barra de Menu

Acesse todas as funções do Rayforge através de menus organizados:

- **Arquivo**: Abrir, salvar, importar, exportar e arquivos recentes
- **Editar**: Desfazer, refazer, copiar, colar, preferências
- **Visualizar**: Zoom, grade, réguas, painéis e modos de visualização
- **Objeto**: Adicionar, editar e gerenciar operações
- **Máquina**: Selecionar e gerenciar máquinas; conectar, jog, origem, iniciar/parar trabalhos
- **Ajuda**: Sobre, Doar, Salvar Log de Debug

**Ajuda → Sobre** (também <kbd>F1</kbd>) mostra a versão do app, a licença e links para o projeto. A
linha **Pasta de logs de sessão** abre no gerenciador de arquivos a pasta que contém os logs de
sessões anteriores, o que é útil quando um mantenedor pede o log de uma execução anterior.

![Diálogo Sobre](/screenshots/about-dialog.webp)

### 2. Barra de Ferramentas

Acesso rápido a controles frequentemente usados:

- **Menu suspenso de máquina**: Selecione sua máquina, veja o status de conexão e veja o tempo
  estimado durante os trabalhos
- **Menu suspenso WCS**: Selecione o Sistema de Coordenadas de Trabalho ativo (G53-G59)
- **Alternar simulação**: Habilitar/desabilitar modo de simulação de trabalho
- **Focar laser**: Alternar modo de focagem do laser
- **Controles de trabalho**: Botões de Origem, Enquadrar, Enviar, Pausar e Cancelar

O menu suspenso de máquina mostra o status de conexão e o estado atual da sua máquina (ex: Ocioso,
Executando) diretamente na barra de ferramentas. Durante a execução do trabalho, também exibe o
tempo restante estimado.

O menu suspenso WCS permite alternar rapidamente entre sistemas de coordenadas. Veja
[Sistemas de Coordenadas de Trabalho](../general-info/coordinate-systems.md) para mais informação.

Botões de alternância de visibilidade foram movidos para botões de sobreposição na própria tela,
então estão sempre à mão enquanto você trabalha. Na tela 2D eles alternam as imagens base das peças
de trabalho, abas, feed de câmera (quando uma câmera está habilitada), movimentos de deslocamento e
zonas de restrição. A [visualização 3D](3d-preview) tem seus próprios botões para a imagem da peça
de trabalho, modelo da máquina, grade, subcamada de operações, material, movimentos de deslocamento
e zonas de restrição. O botão de zonas de restrição só aparece quando sua máquina tem pelo menos uma
zona de restrição configurada.

### 3. Tela

A área de trabalho principal onde você:

- Importa e organiza designs
- Pré-visualiza caminhos de ferramenta
- Posiciona objetos relativos à origem da máquina
- Testa limites de enquadramento

**Controles da Tela:**

- **Pan**: Arrastar clique do meio ou <kbd>espaço</kbd> + arrastar
- **Zoom**: Roda do mouse ou <kbd>ctrl+"+"</kbd> / <kbd>ctrl+"-"</kbd>
- **Resetar Visualização**: <kbd>ctrl+0</kbd> ou Visualizar → Resetar Zoom

### 4. Barra lateral do documento

A barra lateral esquerda mostra uma única árvore para todo o documento, com quatro seções
principais:

- **Material**: todos os itens de material do documento.
- **Peças**: todas as peças e grupos do documento. As peças são globais e não pertencem a uma
  configuração.
- **Configurações**: configurações da máquina. Cada configuração guarda seu WCS, ajustes de rotação
  e o material que pode processar. Os fluxos de trabalho referenciam uma configuração; as
  configurações não afetam a ordem de execução. O botão de marcação em uma linha de configuração
  torna essa configuração ativa; a tela e o enquadramento seguem seu modo e WCS.
- **Operações**: todos os fluxos de trabalho na ordem global de execução, com suas etapas e as peças
  sobre as quais cada etapa opera.

Cada cabeçalho de seção mostra a quantidade de itens que ela contém e um botão **+** que adiciona
esse tipo de item diretamente: material, peças importadas, uma configuração ou um fluxo de trabalho.
Clique duas vezes em um item de material para editar suas propriedades; adicionar uma configuração
abre sua janela de ajustes, e adicionar um fluxo de trabalho também abre a dele. Uma configuração
usada por um fluxo de trabalho não pode ser excluída; exclua primeiro esse fluxo de trabalho. Seções
vazias mostram uma breve indicação em vez de linhas filhas. Clique no cabeçalho de uma seção para
recolhê-la ou expandi-la. Os fluxos de trabalho e suas etapas começam expandidos, de modo que as
peças sobre as quais cada etapa opera fiquem visíveis imediatamente; clique no cabeçalho de um fluxo
de trabalho ou de uma etapa para recolhê-lo ou expandi-lo. Arraste uma peça para um fluxo de
trabalho para adicioná-la a todas as etapas desse fluxo, ou para uma etapa para adicioná-la apenas
ali. Arrastar uma peça que já pertence a uma etapa para outra etapa a move: sobre uma peça dessa
etapa ela assume essa posição, e sobre o cabeçalho da etapa ela é adicionada ao fim. Solte-a sobre
outra peça da mesma lista para reordenar as duas, ou sobre um grupo para movê-la para dentro dele.
Uma linha marca onde a peça vai cair, e o seu recuo mostra a qual lista ela se junta. Grupos e
fluxos de trabalho também podem ser arrastados para reordená-los. Clique com o botão direito em uma
peça para removê-la da etapa ou excluí-la do documento. Clique em uma peça para selecioná-la, clique
com <kbd>shift</kbd> em outra linha para estender a seleção até as linhas intermediárias e clique
com <kbd>ctrl</kbd> em uma linha para adicioná-la ou removê-la. Um clique com
<kbd>ctrl</kbd>+<kbd>shift</kbd> adiciona o intervalo à seleção atual. A seleção é refletida na tela
e no painel de propriedades, então várias peças podem ser movidas, alinhadas, distribuídas ou
agrupadas juntas. Pressione <kbd>espaço</kbd> enquanto a barra lateral estiver em foco para ocultar
ou mostrar os itens selecionados. Ocultar uma peça ou um grupo remove apenas a imagem dela da tela;
as trajetórias das etapas que a têm como alvo continuam visíveis. Cada etapa armazena sua própria
lista de peças; uma etapa sem peças não é executada para nenhuma peça. A tela mostra todas as peças
e materiais do documento.

O alvo de uma etapa também pode ser um grupo em vez de uma peça isolada. Ao arrastar um grupo sobre
uma etapa ou um fluxo de trabalho, o grupo é atribuído como um único alvo em vez de ser dividido em
suas peças, então reorganizá-lo depois mantém a atribuição. O grupo aparece sob a etapa como uma
única linha com o número de peças que abrange; suas peças não são listadas ali separadamente, porque
a atribuição é o grupo, e remover a linha remove o grupo inteiro daquela etapa. Um alvo também pode
ter como escopo uma única camada de origem; a linha mostra então qual camada do grupo a etapa
executa, como **block1** com **Inside**, de modo que um bloco pode ser um único alvo para várias
operações. Uma peça conta como coberta quando uma etapa a nomeia diretamente ou quando ela está
dentro de um grupo que uma etapa tem como alvo; é isso que decide na tela e na pré-visualização 3D
qual fluxo de trabalho colore uma peça.

Fluxos de trabalho e etapas são ambos coloridos, e a cor aparece como uma barra na borda direita da
linha. Etapas novas recebem uma cor e fluxos de trabalho novos não: as etapas carregam a cor, para
que duas operações de um mesmo fluxo se distingam sem nenhuma configuração. A cor de uma etapa tem
precedência para a sua trajetória; sem uma, usa a do seu fluxo de trabalho, e sem nenhuma das duas
vale a cor do laser do cabeçote ativo. Defina ou remova uma cor com a amostra e seu botão de limpar
nas configurações de uma etapa ou de um fluxo de trabalho. Enquanto nada estiver definido, a amostra
mostra a cor do laser, que é com a qual a trajetória será realmente desenhada. A preferência **Cores
de operação** decide de onde as cores vêm: com as cores do laser selecionadas, as cores de etapas e
fluxos de trabalho são ignoradas.

### 5. Propriedades do Item

O painel à direita da tela mostra as propriedades do item selecionado na barra lateral. Quando você
seleciona um fluxo de trabalho na seção **Operações**, o painel lista suas etapas. Cada etapa exibe
seu nome, um resumo (ex: potência e velocidade), e um interruptor **Ativada**, além de botões para
configurações e exclusão. Use o botão **+** no título do painel para adicionar uma etapa. As etapas
podem ser reordenadas arrastando e soltando e são executadas de cima para baixo. O botão de
configurações do fluxo de trabalho abre um diálogo com abas para nome, cor, configuração, estado de
ativação, etapas e pós-processamento do fluxo.

#### Ocultar versus desativar

O botão de olho e o interruptor de ativação respondem a perguntas diferentes:

- **Botão de olho (visibilidade)** oculta um item da tela e da pré-visualização 3D. Em uma peça ou
  grupo, apenas a imagem da peça é ocultada: as trajetórias das etapas que a têm como alvo continuam
  na tela, para que uma operação possa ser inspecionada sem a imagem por baixo. O olho na barra
  sobreposta da tela oculta ou mostra todas as imagens de peças de uma vez e deixa os olhos
  individuais intactos. Um fluxo de trabalho, peça ou etapa oculto continua sendo processado, e sua
  trajetória continua aparecendo no visualizador de G-code. Use-o para inspecionar uma operação de
  cada vez sem alterar o que a máquina fará.
- **Interruptor de ativação** decide se um item produz saída. Uma etapa desativada é tratada como se
  não existisse: sua trajetória sai do trabalho e do G-code, e ela deixa de ser desenhada porque não
  há mais nada a desenhar. Um fluxo de trabalho desativado é ignorado por completo. Clique com o
  botão direito em uma etapa para o mesmo controle como **Desativar etapa**.

Uma etapa oculta continua sendo executada; uma desativada não. Ambos removem a trajetória da tela,
então a barra lateral esmaece o nome de uma etapa desativada.

O stock segue a mesma regra. Clique com o botão direito em um stock e escolha **Desativar stock**:
um stock oculto continua modelado no trabalho e continua delimitando a área em que uma etapa de
recorte recorta, enquanto um desativado fica fora de ambos. Ocultar é a forma de olhar as peças sem
o retângulo de stock atrapalhando.

![Configurações do fluxo de trabalho](/screenshots/workflow-settings.webp)

Clicar no botão de configurações de uma etapa abre um diálogo onde você configura o tipo de
operação, potência do laser, velocidade de corte, assistência de ar, largura do feixe e opções de
pós-processamento. Valores dos controles deslizantes são editáveis — clique em um valor ao lado de
um controle deslizante e digite o número exato que deseja.

Selecionar uma peça de trabalho, material ou grupo mostra suas próprias propriedades, como nome e
posição. O painel pode ser movido quando não for necessário.

### 6. Painel Inferior

O Painel Inferior fornece abas acopláveis que podem ser reorganizadas arrastando e divididas em
múltiplas colunas. As abas disponíveis incluem:

- **Ativos**: Lista itens de estoque e esboços no seu documento.
- **Console**: Terminal interativo para enviar G-code e monitorar a comunicação da máquina.
- **Visualizador G-code**: Exibe o G-code gerado com destaque de sintaxe.
- **Controles**: Controles de jog para posicionamento manual e gerenciamento de WCS.
- **Laser**: Controles de foco e potência para o cabeçote laser ativo.

O tempo estimado do trabalho é mostrado como uma sobreposição no canto inferior direito do canvas.

Veja [Painel Inferior](bottom-panel) para informação detalhada.

## Gerenciamento de Janela

### Painéis

Mostrar/ocultar painéis conforme necessário:

- **Painel Inferior**: Visualizar → Painel Inferior (<kbd>ctrl+l</kbd>)

### Modo Tela Cheia

Foque no seu trabalho com tela cheia:

- Entrar: <kbd>f11</kbd> ou Visualizar → Tela Cheia
- Sair: <kbd>f11</kbd> ou <kbd>esc</kbd>

## Personalização

Personalize a interface em **Editar → Configurações**:

- **Tema**: Claro, escuro ou sistema
- **Unidades**: Milímetros ou polegadas
- **Grade**: Mostrar/ocultar e configurar espaçamento da grade
- **Réguas**: Mostrar/ocultar réguas na tela

---

**Páginas Relacionadas:**

- [Sistemas de Coordenadas de Trabalho](../general-info/coordinate-systems.md) - WCS
- [Ferramentas da Tela](canvas-tools) - Ferramentas para manipular designs
- [Painel Inferior](bottom-panel) - Controle manual da máquina, status e logs
- [Visualização 3D](3d-preview) - Visualizar caminhos de ferramenta em 3D
