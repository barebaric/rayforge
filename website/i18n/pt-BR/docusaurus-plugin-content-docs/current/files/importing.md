# Importando arquivos

O Rayforge suporta a importação de vários formatos de arquivo, vetoriais e raster. Esta página
explica como importar arquivos e otimizá-los para obter os melhores resultados.

## Formatos de arquivo suportados

### Formatos vetoriais

| Formato         | Extensão          | Método de importação                                | Ideal para                               |
| --------------- | ----------------- | --------------------------------------------------- | ---------------------------------------- |
| **SVG**         | `.svg`, `.svgz`   | Vetores diretos ou vetorização                      | Gráficos vetoriais, logos, designs       |
| **DXF**         | `.dxf`            | Vetores diretos                                     | Desenhos CAD, projetos técnicos          |
| **CorelDRAW**   | `.cdr`            | Vetores diretos                                     | Desenhos do CorelDRAW                    |
| **PDF**         | `.pdf`            | Vetores diretos ou vetorização                      | Documentos com conteúdo vetorial         |
| **LightBurn**   | `.lbrn`, `.lbrn2` | Vetores diretos                                     | Projetos LightBurn                       |
| **Ruida**       | `.rd`             | Vetores diretos                                     | Arquivos de trabalho controlador Ruida   |
| **Illustrator** | `.ai`             | Vetores diretos ou vetorização                      | Logotipos do Illustrator                 |
| **EPS**         | `.eps`, `.ps`     | Vetores diretos ou vetorização (requer Ghostscript) | Logotipos, arte para impressão           |
| **HPGL**        | `.plt`, `.hpgl`   | Vetores diretos                                     | Arquivos de plotter e plotter de recorte |
| **G-code**      | `.gcode`, `.nc`   | Vetores diretos                                     | Saída de G-code de CAM e laser           |

### Formatos raster

| Formato  | Extensão        | Método de importação | Ideal para                          |
| -------- | --------------- | -------------------- | ----------------------------------- |
| **PNG**  | `.png`          | Vetorização          | Fotos, imagens com transparência    |
| **JPEG** | `.jpg`, `.jpeg` | Vetorização          | Fotos, imagens de tom contínuo      |
| **BMP**  | `.bmp`          | Vetorização          | Gráficos simples, capturas de tela  |
| **GIF**  | `.gif`          | Vetorização          | Gráficos simples, animações         |
| **TIFF** | `.tif`, `.tiff` | Vetorização          | Digitalizações, arte para impressão |
| **WebP** | `.webp`         | Vetorização          | Imagens da web                      |

<!-- prettier-ignore-start -->
:::note[Importação de imagens raster]
Todas as imagens raster são **vetorizadas** para criar caminhos vetoriais que podem ser usados em
operações a laser. A qualidade depende da configuração da vetorização.
:::
<!-- prettier-ignore-end -->

---

## Importando arquivos

### O diálogo de importação

O Rayforge oferece um diálogo de importação unificado com pré-visualização ao vivo e opções de
configuração para todos os tipos de arquivo suportados. O diálogo permite:

- **Pré-visualizar a importação** antes de adicioná-la ao documento
- **Configurar o traçado** para imagens raster
- **Escolher o método de importação** para arquivos SVG (vetores diretos ou traçado)
- **Ajustar parâmetros** como limite, inverter e limite automático

![Diálogo de importação](/screenshots/import-dialog-svg.webp)

### Configurações de importação

**Modo de importação** oferece as formas de ler um formato e só aparece quando há mais de uma:

- **Usar vetores originais** importa a geometria armazenada no arquivo.
- **Importar imagem inteira** traz a imagem como uma única figura.
- **Traçar imagem** converte um bitmap em vetores, com as configurações de traçado logo abaixo.

Formatos com uma única forma de leitura escondem a escolha, e o grupo passa a conter apenas as
configurações dessa forma.

### Origem das camadas

**Origem das camadas** decide em que a importação divide o arquivo, o que por sua vez decide os
fluxos de trabalho e as etapas. Ela não altera os grupos e as peças: esses são sempre a estrutura
que o arquivo tem.

Todo formato oferece **Importação plana**, que coloca tudo em um fluxo de trabalho. Formatos que
conseguem expressar mais também oferecem as camadas do próprio arquivo, e alguns oferecem **Cores**,
uma unidade por cor do arquivo. Escolher **Importação plana** esconde a lista de camadas, porque não
há nada a selecionar.

Um arquivo com uma única camada ainda a lista. A última camada restante não pode ser desligada, de
modo que uma importação sempre traz algo.

### Fluxos de trabalho

**Fluxo de trabalho** decide para onde vão as peças importadas. **Novo fluxo de trabalho** é o
padrão: a importação cria um fluxo próprio com um passo por camada de origem, de modo que o conteúdo
importado fica separado do que já existe no documento. Cada passo é nomeado pela sua operação e pela
camada, por exemplo **Contorno Inside**; com uma origem de cores, pela operação e pela cor, por
exemplo **Contorno #ff0000**. Escolher um fluxo existente em vez disso adiciona todas as peças
importadas a ele.

**Ordem de execução** aparece enquanto **Novo fluxo de trabalho** está escolhido, porque descreve o
fluxo que a importação cria; um fluxo existente já roda na própria ordem. Ela decide se as camadas
rodam uma após a outra (**Passo a passo**) ou se cada peça é concluída em todas as suas camadas
antes de a próxima começar (**Peça por peça**). Passo a passo combina com um arquivo cujas camadas
são etapas de um mesmo trabalho, como cortar e gravar o mesmo desenho. Peça por peça combina com um
arquivo cujos grupos reúnem as camadas de cada peça.

Quando os grupos de um arquivo reúnem as camadas de uma peça, o passo de cada camada tem como alvo o
grupo, com escopo limitado a essa camada. A linha do alvo sob o passo mostra qual camada ele
executa, como **block1 · Inside**, de modo que um bloco pode ser o alvo de várias operações enquanto
cada uma se limita à própria geometria.

O diálogo é o mesmo para todos os formatos. O que muda é o que cada formato consegue expressar: um
arquivo vetorial oferece suas camadas, um bitmap oferece as configurações de traçado, e um formato
sem escolha própria esconde o grupo de configurações por completo.

Arquivos que trazem seus próprios grupos, como blocos DXF e arquivos LightBurn, são importados com
essa estrutura: a árvore do documento mostra os grupos aninhados como no arquivo, e cada peça
aparece sob o grupo a que pertence. Mover ou escalar um grupo move tudo dentro dele. Recarregar o
arquivo após uma edição mantém os grupos e associa cada peça à sua equivalente na nova versão.

### Método 1: Menu Arquivo

1. **Importar arquivo** (ou Ctrl+I)
2. **Selecionar o arquivo** no seletor de arquivos
3. **Configurar as definições de importação** no diálogo de importação
4. **Visualizar** o resultado antes de importar
5. **Clicar em Importar** para adicionar à tela e à árvore do documento

### Método 2: Arrastar e soltar

1. **Arrastar o arquivo** do gerenciador de arquivos
2. **Soltar sobre** a tela do Rayforge
3. **Configurar as definições de importação** no diálogo de importação
4. **Visualizar** o resultado antes de importar
5. **Clicar em Importar** para adicionar à tela e à árvore do documento

O Rayforge também registra seus formatos de importação no sistema operacional, então um duplo clique
em um arquivo compatível ou **Abrir com → Rayforge** abre diretamente o diálogo de importação.

### Método 3: Linha de comando

```bash
# Abrir o Rayforge com um arquivo
rayforge myfile.svg

# Múltiplos arquivos
rayforge file1.svg file2.dxf
```

### Redimensionamento automático na importação

Ao importar arquivos maiores que a área de trabalho da sua máquina, o Rayforge automaticamente:

1. **Reduz a escala** do conteúdo importado para caber dentro dos limites da máquina
2. **Preserva a proporção** durante o redimensionamento
3. **Centraliza** o conteúdo redimensionado no espaço de trabalho
4. **Exibe uma notificação** com a opção de desfazer o redimensionamento

A notificação de redimensionamento aparece como uma mensagem toast:

- ⚠️ "O item importado era maior que a área de trabalho e foi reduzido para caber."
- Inclui um botão **"Redefinir"** para desfazer o redimensionamento automático
- O toast permanece visível até ser descartado ou a ação de redefinição ser executada

Isso garante que seus designs sempre se ajustem às capacidades da sua máquina, dando-lhe a
flexibilidade de restaurar o tamanho original, se necessário.

### Mantendo os arquivos importados sincronizados

Ao importar um arquivo, o Rayforge mantém um link para ele no disco. Se o arquivo mudar mais tarde —
por exemplo, depois de editá-lo e salvá-lo novamente no Inkscape ou no seu programa de CAD — o
Rayforge oferece recarregar o conteúdo importado, para que seu projeto não mantenha geometria
desatualizada.

![O diálogo de arquivo importado alterado](/screenshots/source-changed-dialog.webp)

Esse comportamento é controlado pela opção **Vigiar arquivos importados** em Configurações → Geral.
Quando ativada (o padrão), o Rayforge verifica os arquivos vinculados enquanto o projeto está aberto
— inclusive logo após abri-lo — e mostra um diálogo para cada arquivo que mudou no disco:

- **Recarregar** substitui o conteúdo importado pela nova versão. A posição, o tamanho e as
  configurações das peças de trabalho afetadas são mantidos, e toda a recarga é uma única etapa de
  desfazer.
- **Ignorar** mantém o conteúdo atual. Você será perguntado novamente na próxima vez que o arquivo
  mudar.
- Ative **Sempre recarregar este arquivo sem perguntar** para recarregar esse arquivo
  automaticamente de agora em diante. Arquivos marcados assim são recarregados sem perguntar.

Quando vários arquivos vinculados mudaram ao mesmo tempo, o diálogo os lista e permite escolher
quais recarregar.

<!-- prettier-ignore-start -->
:::note[A recarga ajusta o documento]
Recarregar traz o documento de volta em linha com o arquivo: elementos que foram adicionados a ele
aparecem no projeto, elementos que não estão mais nele são removidos, e abas de fixação que
acabarem a mais de 1 mm do novo contorno são descartadas. Elementos que você editou no Rayforge
ficam inalterados. Uma notificação resume o que a recarga alterou.
:::
<!-- prettier-ignore-end -->

### Recarga e revinculação manuais

Você também pode recarregar ou revincular manualmente a qualquer momento via **Arquivo → Recarregar
do disco** e **Arquivo → Revincular arquivo de origem…**, ou pelo menu de contexto da seleção na
tela, da barra lateral ou do navegador de ativos. **Recarregar do disco** relê os arquivos por trás
das peças de trabalho selecionadas. Quando o arquivo vinculado não pode ser encontrado, o Rayforge
sugere revinculá-lo em vez disso.

**Revincular arquivo de origem…** aponta uma fonte importada para um arquivo diferente. Isso é útil
quando um arquivo foi movido ou renomeado, ou quando um projeto é aberto em outro computador e o
arquivo vinculado está ausente. As peças de trabalho mantêm sua posição e configurações e mostram o
conteúdo do novo arquivo.

---

## Importação SVG

SVG (Scalable Vector Graphics) é o **formato recomendado** para designs vetoriais.

<!-- prettier-ignore-start -->
:::tip[Automatizar a atribuição de etapas]
Você pode configurar
[Regras de Cor](../application-settings/color-rules.md) para atribuir automaticamente tipos de etapa
(Contorno, Gravação, etc.) com base nas cores do seu SVG. Quando existem regras, o diálogo de
importação agrupa formas por cor por padrão para que as regras entrem em vigor.
:::
<!-- prettier-ignore-end -->

### Opções de importação no diálogo

Ao importar SVG, o diálogo de importação oferece um interruptor para escolher entre dois métodos:

#### 1. Usar vetores originais (Recomendado)

Esta opção está habilitada por padrão no diálogo de importação.

**Como funciona:**

- Analisa o SVG e converte caminhos diretamente em geometria do Rayforge
- Preservação de alta fidelidade de curvas e formas
- Mantém os dados vetoriais exatos

**Vantagens:**

- Melhor qualidade e precisão
- Caminhos editáveis
- Menor tamanho de arquivo

**Desvantagens:**

- Alguns recursos SVG avançados não são suportados
- SVGs complexos podem apresentar problemas

**Usar para:**

- Designs vetoriais limpos do Inkscape, Illustrator
- Complexidade de simples a moderada
- Designs sem recursos SVG avançados

#### 2. Vetorizar bitmap

Desative "Usar vetores originais" para usar este método.

**Como funciona:**

- Renderiza o SVG primeiro como imagem raster
- Vetoriza a imagem renderizada para criar vetores
- Mais compatível, porém menos preciso

**Vantagens:**

- Lida com recursos SVG complexos
- Método de fallback robusto
- Suporta efeitos e filtros

**Desvantagens:**

- Perda de qualidade por rasterização
- Tamanhos de arquivo maiores
- Menos preciso

**Usar para:**

- SVGs cuja importação direta falha
- SVGs com efeitos, filtros, gradientes
- Quando a importação direta produz erros

### Seleção de camadas e geometria não agrupada

Com **Usar vetores originais**, a lista **Selecionar camadas** mostra uma entrada por camada SVG
nomeada (ou por cor, ao agrupar por cores). As formas que ficam fora de qualquer camada nomeada são
oferecidas como uma camada extra **Não agrupado**, ativada por padrão, para que sejam importadas e
cortadas como qualquer outra camada. Desmarcar uma camada exclui sua geometria tanto da visualização
quanto dos percursos de ferramenta gerados.

### Visualização em tempo real

O diálogo de importação mostra uma visualização em tempo real de como seu SVG será importado:

- Os caminhos vetoriais são exibidos em sobreposição azul
- No modo de vetorização, a imagem original é mostrada com os caminhos vetorizados
- A visualização atualiza em tempo real conforme você altera as definições

### Boas práticas SVG

**Prepare seu SVG para obter os melhores resultados:**

1. **Converter texto em caminhos:**
   - Inkscape: `Caminho → Objeto para caminho`
   - Illustrator: `Tipo → Criar contornos`

2. **Simplificar caminhos complexos:**
   - Inkscape: `Caminho → Simplificar` (Ctrl+L)
   - Remover nós desnecessários

3. **Desagrupar grupos aninhados:**
   - Achatar a hierarquia quando possível
   - `Objeto → Desagrupar` (Ctrl+Shift+G)

4. **Remover elementos ocultos:**
   - Excluir guias, grades, linhas de construção
   - Remover objetos invisíveis/transparentes

5. **Salvar como SVG simples:**
   - Inkscape: "SVG simples" ou "SVG otimizado"
   - Não "SVG do Inkscape" (contém metadados extras)

6. **Verificar unidades do documento:**
   - Definir como mm ou polegadas, conforme apropriado
   - O Rayforge usa mm internamente

**Recursos SVG comuns que podem não ser importados:**

- Gradientes (converter em preenchimentos sólidos ou raster)
- Filtros e efeitos (achatar para caminhos)
- Máscaras e caminhos de recorte (expandir/achatar)
- Imagens raster incorporadas (exportar separadamente)
- Texto (converter em caminhos primeiro)

### Grupos

Os grupos do desenho chegam como grupos no Rayforge, de modo que uma unidade organizada no seu
editor pode ser movida, dimensionada ou excluída como um todo. Grupos aninhados dentro de outros
grupos chegam aninhados da mesma forma, então a estrutura que você organizou é a estrutura que você
edita.

Uma camada não é um grupo: ela continua sendo uma camada, e os grupos dentro dela se tornam grupos
no documento. Formas fora de qualquer grupo permanecem peças separadas, ou vão para a camada **Não
agrupado** quando estão fora de toda camada nomeada.

---

## Importação DXF

DXF (Drawing Exchange Format) é comum em softwares CAD.

### Versões DXF

O Rayforge suporta formatos DXF padrão:

- **R12/LT2** (recomendado) - Melhor compatibilidade
- **R13, R14** - Bom suporte
- **R2000+** - Geralmente funciona, mas R12 é mais seguro

**Dica:** Exporte como DXF R12/LT2 para compatibilidade máxima.

### Aplanamento das coordenadas Z

Alguns exportadores CAD gravam arquivos DXF com geometria em diferentes alturas de Z — por exemplo,
um modelo 3D exportado com os contornos das faces superior e inferior de uma peça. O Rayforge é um
programa 2D: em uma máquina com eixo Z, esses valores de Z se tornam movimentos reais de Z no
trabalho, e a cabeça pode mergulhar abaixo da superfície do material e colidir.

Quando um arquivo DXF contém geometria em mais de uma altura de Z, o diálogo de importação oferece
por isso uma opção **Aplanar coordenadas Z** (no grupo **Geometria**). Ela vem ativada por padrão e
projeta toda a geometria importada no plano Z=0. Você pode desativá-la para manter as alturas Z
originais — o diálogo então avisa que o caminho da ferramenta vai se mover em Z, o que só é seguro
se você souber que seu arquivo precisa disso (por exemplo, para recriar uma altura de foco
específica por forma).

Em desenhos planos a opção não é mostrada; não há nada a aplanar.

### Reparar contornos abertos

Exportadores CAD costumam gravar um contorno como muitas linhas e arcos separados cujas extremidades
apenas se aproximam. Um arquivo assim é importado como um monte de fragmentos abertos, que não podem
ser deslocados, divididos em peças nem cortados como trajeto fechado — o sintoma típico é que
**Objeto → Dividir** parece não fazer nada.

Exportadores propensos a isso oferecem a opção **Reparar contornos abertos** no diálogo de
importação. Ela vem desligada e aparece no grupo **Configurações de importação**. Quando ativada, o
Rayforge une segmentos cujas extremidades ficam dentro da tolerância **Folga de junção**, fecha
qualquer contorno cujas próprias extremidades se encontrem em seguida e descarta contornos
duplicados. Nenhum ponto existente é movido: cada junção é preenchida com um segmento reto, então a
forma cresce no máximo a tolerância em cada ponto de junção.

Mantenha **Folga de junção** no mínimo para que o Rayforge escolha uma tolerância adequada ao
tamanho do desenho. Aumente-a se ainda restarem contornos abertos após a importação — o diálogo
informa quantos sobraram. Um valor alto demais pode unir contornos sem relação.

### Blocos

Arquivos CAD costumam agrupar peças repetidas ou relacionadas em blocos e posicioná-las com
entidades INSERT. O Rayforge importa cada INSERT como um grupo, então uma peça usada várias vezes
chega como um grupo que você pode mover, redimensionar ou excluir como uma unidade. O conteúdo que
não faz parte de um bloco continua sendo uma peça de trabalho separada.

Todas as peças de um bloco permanecem em um único grupo, mesmo quando o conteúdo do bloco está
distribuído por várias camadas: o passo de cada camada tem como alvo o grupo e executa apenas a
geometria dessa camada, e o bloco ainda pode ser movido, redimensionado ou excluído como uma
unidade.

### Dicas para importação DXF

**Antes de exportar do CAD:**

1. **Simplificar o desenho:**
   - Remover camadas desnecessárias
   - Excluir dimensões e anotações
   - Remover objetos 3D (usar projeção 2D)

2. **Verificar unidades:**
   - Confirmar as unidades do desenho (mm vs polegadas)
   - O Rayforge assume mm por padrão

3. **Achatar camadas:**
   - Considerar exportar apenas camadas relevantes
   - Ocultar ou excluir camadas de construção

4. **Usar precisão adequada:**
   - A precisão do laser é tipicamente 0,1 mm
   - Não exagere na especificação de precisão

**Após a importação:**

- Verificar a escala (unidades DXF podem precisar de ajuste)
- Confirmar se todos os caminhos foram importados corretamente
- Excluir elementos de construção indesejados

---

## Importação do CorelDRAW

Os arquivos do CorelDRAW (`.cdr`) são lidos nativamente, sem precisar do CorelDRAW instalado. O
Rayforge lê os desenhos do CorelDRAW 7 ao X7, tanto arquivos simples quanto os pacotes ZIP de
versões posteriores.

**Recursos suportados:**

- ✓ Curvas, caminhos, arcos, elipses e retângulos arredondados
- ✓ Texto importado como contornos
- ✓ Camadas nomeadas, selecionáveis na janela de importação
- ✓ Transformações de objetos, grupos e camadas
- ✓ Camadas e objetos ocultos são omitidos

**Limitações:**

- ✗ Apenas a primeira página do desenho é importada; as demais são informadas
- ✗ Bitmaps e tipos de objeto não suportados são informados como avisos e omitidos
- ✗ Preenchimentos, contornos e fontes incorporadas são ignorados; o texto é desenhado com a fonte
  instalada mais próxima, então os glifos podem diferir do CorelDRAW
- ✗ Arquivos CMX são reconhecidos, mas não podem ser lidos

**Quando usar:**

- Abrir designs que só existem como arquivo do CorelDRAW
- Migrar um fluxo de trabalho do CorelDRAW para o Rayforge

---

## Importação PDF

Os arquivos PDF podem conter gráficos vetoriais, imagens raster, ou ambos.

### Importação vetorial direta

Ao importar um PDF que contém caminhos vetoriais, o Rayforge pode importá-los diretamente — assim
como arquivos SVG ou DXF. Isso fornece geometria limpa e escalável sem perda de qualidade por
rasterização.

Se o PDF contiver camadas, o Rayforge as detecta e permite escolher quais importar. Cada camada
torna-se um fluxo de trabalho separado com suas peças no seu documento. Isso funciona da mesma forma
que a importação de camadas SVG: ative ou desative camadas individuais no diálogo de importação
antes de importar.

Isso é especialmente útil para PDFs exportados de softwares de design como Illustrator ou Inkscape,
onde os caminhos vetoriais estão limpos e bem organizados.

### Texto

O texto é importado como contornos de glifos, então é cortado e gravado como o resto do desenho. O
Rayforge usa a fonte incorporada no PDF quando existe; caso contrário, substitui pela fonte do
sistema mais próxima. Fontes Type3, escrita vertical e fontes que usam um CMap diferente de Identity
são ignoradas. Quando um glifo de uma fonte incorporada não pode ser usado, o Rayforge avisa nas
advertências de importação e desenha o substituto do sistema.

### Fallback: Renderizar e vetorizar

Para PDFs que não contêm dados vetoriais utilizáveis — documentos digitalizados, fotos incorporadas,
ou PDFs onde o texto não foi convertido em contornos — o Rayforge pode recorrer à renderização do
PDF como imagem e vetorizá-lo. Isso funciona da mesma forma que a importação de imagens raster.

### Dicas para importação PDF

**Melhores resultados:**

1. **Usar PDFs vetoriais**: PDFs criados a partir de softwares vetoriais (Illustrator, Inkscape)
   produzem os resultados mais limpos com importação direta.

2. **Verificar camadas**: Se o seu PDF tiver camadas, elas serão listadas no diálogo de importação.
   Selecione apenas as camadas necessárias.

3. **Para documentos com texto**: Exporte como SVG com fontes convertidas em caminhos para melhor
   qualidade, ou use o fallback de renderizar e vetorizar.

4. **Usar a visualização do diálogo de importação**: Ajuste as definições de limiar e inversão ao
   usar o modo de vetorização. A visualização mostra exatamente como o PDF será vetorizado.

---

## Importação Ruida

Os arquivos Ruida (.rd) são arquivos de trabalho binários proprietários usados pelos controladores
Ruida em muitas máquinas de corte a laser. Esses arquivos contêm tanto geometria vetorial quanto
configurações do laser organizadas em camadas (cores).

**Após a importação:**

- **Verificar escala** - Confirmar se as dimensões correspondem ao tamanho esperado
- **Revisar fluxos de trabalho** - Garantir que todas as camadas de origem foram importadas
  corretamente
- **Validar caminhos** - Confirmar se todos os caminhos de corte estão presentes

### Limitações

- **Importação somente leitura** - Arquivos Ruida só podem ser importados, não exportados
- **Formato binário** - Edição direta dos arquivos .rd originais não é suportada
- **Recursos proprietários** - Alguns recursos avançados do Ruida podem não ser totalmente
  suportados

---

## Importação LightBurn

Arquivos LightBurn (.lbrn / .lbrn2) são arquivos de projeto proprietários usados pelo software de
corte a laser LightBurn. Eles armazenam geometria vetorial organizada em camadas coloridas com
configurações de laser ajustáveis.

**Após a importação:**

- **Revisar fluxos de trabalho** — As camadas do LightBurn são mapeadas para fluxos de trabalho com
  nomes correspondentes
- **Verificar configurações do laser** — As configurações de potência, velocidade e passes das
  camadas do LightBurn são preservadas
- **Validar caminhos** — Confirmar se todos os caminhos de corte estão presentes e corretamente
  posicionados

### Grupos

Os grupos do projeto chegam como grupos no Rayforge, de modo que uma unidade organizada no LightBurn
pode ser movida, dimensionada ou excluída como um todo. Um grupo se torna um grupo no documento que
contém uma peça para cada camada sobre a qual o grupo desenha; a camada em si permanece um objeto
separado, e cada peça referencia a camada de onde veio. O passo de cada camada tem como alvo o grupo
e executa apenas a geometria dessa camada, então um grupo que abrange várias camadas continua
cortando cada camada com suas próprias configurações.

Grupos aninhados dentro de outros grupos chegam aninhados da mesma forma, então a estrutura que você
organizou no LightBurn é a estrutura que você edita no Rayforge. Formas fora de qualquer grupo
permanecem peças separadas.

### Limitações

- **Importação somente leitura** — arquivos LightBurn só podem ser importados, não exportados
- **Formato binário** — Edição direta dos arquivos .lbrn originais não é suportada
- **Recursos proprietários** — Alguns recursos avançados do LightBurn podem não ser totalmente
  suportados

---

## Importação de G-code

G-code (`.gcode`, `.ngc`, `.nc`, `.tap`, `.gc`) é importado apenas como geometria. O Rayforge lê
movimentos G0/G1/G2/G3, unidades G20/G21 e modos de distância G90/G91, incluindo arcos I/J e R.
Movimentos rápidos e movimentos de avanço com velocidade do fuso zero são tratados como
deslocamentos, para que as passadas de preenchimento e a sobrevarredura do LightBurn não se tornem
linhas de corte. Avanço, potência, fuso e refrigerante são ignorados e o arquivo chega como uma
único fluxo de trabalho.

**Após a importação:**

- **Atribuir operações** — Escolha você mesmo as configurações de corte ou gravação; elas não são
  lidas do arquivo
- **Verificar a escala** — Confirme se as dimensões correspondem ao sistema de coordenadas da
  máquina
- **Revisar instruções ignoradas** — Uma notificação lista as instruções que o Rayforge não pôde
  aplicar

### Limitações

- **Sem configurações de laser** — Velocidade e potência não são importadas
- **Deslocamentos excluídos** — Apenas movimentos de corte se tornam geometria
- **Instruções não suportadas** — Ciclos fixos, compensação de ferramenta, sub-rotinas e planos
  diferentes de XY são ignorados

---

## Importação de Illustrator e EPS

Arquivos do Illustrator salvos com compatibilidade com PDF, o padrão desde o Illustrator 9, são
importados exatamente como arquivos PDF, com a mesma seleção de camadas e as mesmas opções de
vetorização.

Arquivos EPS, PostScript e arquivos antigos do Illustrator são primeiro convertidos em PDF com o
Ghostscript. Instale o Ghostscript se a caixa de diálogo de importação informar que ele está
faltando. Se não puder instalá-lo, exporte o desenho como PDF ou SVG no programa que o criou.

---

## Importação de imagens raster (PNG, JPG, BMP, GIF, TIFF, WebP)

As imagens raster são **vetorizadas** para criar caminhos vetoriais usando o diálogo de importação.

### Processo de vetorização no diálogo

**Como funciona:**

1. **Imagem carregada** no diálogo de importação
2. **Visualização em tempo real** mostra o resultado da vetorização
3. **Definições de vetorização** podem ser ajustadas em tempo real
4. **Caminhos vetoriais criados** a partir das bordas vetorizadas
5. **Caminhos adicionados** ao documento como peças de trabalho ao importar

### Configuração da vetorização no diálogo

O diálogo de importação fornece estes parâmetros ajustáveis:

| Parâmetro             | Descrição           | Efeito                                                  |
| --------------------- | ------------------- | ------------------------------------------------------- |
| **Limiar automático** | Detecção automática | Quando ativado, encontra automaticamente o limiar ideal |
| **Limiar**            | Corte preto/branco  | Menor = mais detalhes, maior = mais simples             |
| **Inverter**          | Inverter cores      | Vetoriza objetos claros em fundo escuro                 |

**As definições padrão** funcionam bem para a maioria das imagens. O diálogo mostra uma visualização
em tempo real que atualiza conforme você ajusta esses parâmetros, permitindo refinar a vetorização
antes de importar.

### Preparando imagens para vetorização

**Para melhores resultados:**

1. **Alto contraste:**
   - Ajustar brilho/contraste em um editor de imagens
   - Distinção clara entre primeiro plano e fundo

2. **Fundo limpo:**
   - Remover ruído e artefatos
   - Fundo branco sólido ou transparente

3. **Resolução adequada:**
   - 300-500 DPI para fotos
   - Muito alta = vetorização lenta, muito baixa = qualidade ruim

4. **Recortar ao conteúdo:**
   - Remover bordas desnecessárias
   - Focar na área a ser gravada/cortada

5. **Converter para preto e branco:**
   - Para corte: preto e branco puro
   - Para gravação: tons de cinza são aceitáveis

**Ferramentas de edição de imagens:**

- GIMP (gratuito)
- Photoshop
- Krita (gratuito)
- Paint.NET (gratuito, Windows)

### Qualidade da vetorização

**Bons candidatos para vetorização:**

- Logos com bordas definidas
- Imagens de alto contraste
- Arte linear e desenhos
- Texto (embora vetorial seja melhor)

**Maus candidatos para vetorização:**

- Imagens de baixa resolução
- Fotos com bordas suaves
- Imagens com gradientes
- Fotos muito detalhadas ou complexas

---

## Páginas relacionadas

- [Formatos suportados](formats) - Especificações detalhadas dos formatos
- [Exportando G-code](exporting) - Opções de saída
- [Início rápido](../getting-started/quick-start.md) - Tutorial de primeira importação
- [Regras de Cor](../application-settings/color-rules.md) - Mapeia cores SVG para tipos de etapa na
  importação
