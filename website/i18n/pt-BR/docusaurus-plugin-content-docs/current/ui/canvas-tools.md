# Ferramentas de Tela

A tela fornece um conjunto abrangente de ferramentas para manipular designs, medir e preparar seus
trabalhos a laser.

## Ferramenta de Seleção

Selecione, mova e transforme objetos na tela.

**Uso:**

- Clique para selecionar um único objeto
- <kbd>ctrl</kbd> + clique para selecionar múltiplos objetos
- Arraste para criar caixa de seleção
- Clique e arraste objetos selecionados para mover

**Teclas Modificadoras Durante o Arraste:**

Segurar teclas modificadoras enquanto arrasta muda o comportamento:

- <kbd>ctrl</kbd> enquanto **move**: Ajusta o objeto à grade de 5mm, facilitando o alinhamento
  preciso
- <kbd>ctrl</kbd> enquanto **rotaciona**: Ajusta a rotação em incrementos de 5 graus para ângulos
  consistentes
- <kbd>shift</kbd> enquanto **escala**: Restringe as proporções (escala uniforme)
- <kbd>ctrl</kbd> enquanto **escala**: Escala a partir do centro em vez da borda oposta

**Alças de Transformação:**

- **Alças de canto**: Escala proporcionalmente (segure <kbd>shift</kbd> para escalar não
  proporcionalmente)
- **Alças de borda**: Escala em uma direção
- **Alça de rotação**: Clique uma vez em um objeto selecionado para alternar o modo de rotação,
  depois arraste para rotacionar ao redor do ponto central

**Atalhos de Teclado:**

- <kbd>setas</kbd>: Move objetos selecionados em 1 unidade
- <kbd>shift+setas</kbd>: Move em 10 unidades
- <kbd>ctrl+d</kbd>: Duplica seleção

## Ferramenta Pan

Navegue pela tela sem mover objetos acidentalmente.

**Uso:**

- Clique e arraste para mover a visualização
- Alternativamente, segure <kbd>espaço</kbd> com qualquer ferramenta ativa e arraste

## Ferramenta Zoom

Aplique zoom em áreas específicas do seu design.

**Uso:**

- Clique para aumentar zoom no ponto
- <kbd>alt</kbd> + clique para diminuir zoom
- Clique e arraste para aplicar zoom em área específica

**Atalhos:**

- <kbd>ctrl+"+"</kbd>: Aumenta zoom
- <kbd>ctrl+"-"</kbd>: Diminui zoom
- <kbd>ctrl+0</kbd>: Reseta zoom (ajustar à janela)
- Roda do mouse: Aumenta/diminui zoom na posição do cursor

## Ferramenta de Medição

Meça distâncias e ângulos na tela.

**Uso:**

- Clique no ponto inicial
- Clique no ponto final para completar a medição
- A medição é exibida nas unidades atuais (mm ou polegadas)

**Recursos:**

- Distância entre dois pontos
- Ângulo relativo à horizontal
- Visualização em tempo real enquanto mede

## Ferramentas de Alinhamento

Alinhe e distribua múltiplos objetos.

**Opções de Alinhamento:**

- Alinhar bordas esquerdas
- Alinhar bordas direitas
- Alinhar bordas superiores
- Alinhar bordas inferiores
- Alinhar centros horizontais
- Alinhar centros verticais

**Opções de Distribuição:**

- Distribuir horizontalmente
- Distribuir verticalmente
- Espaçamento igual

**Uso:**

1. Selecione múltiplos objetos
2. Escolha a opção de alinhamento/distribuição na barra de ferramentas ou menu Editar
3. Os objetos são alinhados/distribuídos imediatamente

## Grade e Snap

Auxilie no posicionamento preciso com grade e snap.

**Grade:**

- Alternar: Visualizar → Mostrar Grade (<kbd>ctrl+g</kbd>)
- Configure espaçamento nas Preferências
- Apenas guia visual (snap opcional)

**Snap:**

- **Snap para Grade**: Alinha objetos aos pontos da grade
- **Snap para Objetos**: Alinha às bordas de outros objetos
- **Snap para Origem**: Alinha à origem da máquina (0,0)

Alternar snap: Visualizar → Snap (<kbd>ctrl+shift+g</kbd>)

## Transformação de Objeto

Transforme objetos numericamente para precisão.

**Acessível via Painel de Propriedades:**

- **Posição (X, Y)**: Coordenadas exatas
- **Tamanho (L, A)**: Dimensões exatas
- **Rotação**: Graus da horizontal
- **Escala**: Porcentagem do tamanho original

## Operações Booleanas

Combine ou subtraia formas:

- **União**: Mescla formas sobrepostas
- **Diferença**: Subtrai uma forma de outra
- **Interseção**: Mantém apenas áreas sobrepostas
- **Exclusão**: Remove áreas sobrepostas

**Uso:**

1. Selecione dois ou mais objetos vetoriais
2. Escolha a operação booleana no menu Editar
3. O resultado substitui os objetos selecionados

## Dicas para Uso Eficiente da Tela

1. **Use atalhos de teclado**: Muito mais rápido que cliques na barra de ferramentas
2. **Domine pan e zoom**: Essencial para designs grandes ou detalhados
3. **Use snap para grade**: Acelera o alinhamento para layouts retangulares
4. **Meça primeiro**: Verifique dimensões antes de gerar G-code
5. **Agrupe objetos relacionados**: Mais fácil de mover e organizar (<kbd>ctrl+g</kbd> para agrupar)

O contorno tracejado de uma peça ou de um grupo só aparece enquanto você passa o mouse sobre o
objeto na tela ou sobre sua linha na árvore de Peças.

## Edição de Vetores

Clique duas vezes em uma peça de trabalho importada na tela para entrar no modo de edição de
vetores. Neste modo, você pode selecionar e excluir segmentos de vetor individuais da peça de
trabalho, e editar seus nós.

Clique em um segmento para selecioná-lo, ou arraste um quadro ao redor de vários. Os nós do contorno
selecionado aparecem como pequenos quadrados, e as alças das curvas selecionadas como pontos
redondos:

- **Arraste um nó** para movê-lo; as alças de curva vizinhas acompanham. Em um caminho fechado, o nó
  inicial e o final são um só nó.
- **Arraste uma alça** para mudar a forma de uma curva.
- Clique em um nó e pressione <kbd>Delete</kbd> para removê-lo; os segmentos dos dois lados se unem
  em um. Sem nenhum nó selecionado, <kbd>Delete</kbd> remove os segmentos selecionados.
- Aponte para um segmento e pressione <kbd>I</kbd> para inserir um nó ali.
- Pressione <kbd>C</kbd> para transformar os segmentos selecionados em curvas, ou de volta em linhas
  retas quando todos já forem curvas.

Toda alteração pode ser desfeita. Esboços são editados no esboçador.

Para sair do modo de edição de vetores, clique fora da peça de trabalho ou pressione
<kbd>Escape</kbd>.

Para fechar lacunas, unir partes abertas, excluir caminhos duplicados ou separar uma peça de
trabalho, use as ferramentas de [Limpeza de caminhos](../features/path-cleanup.md).

---

**Próximo**: [Visualização 3D →](3d-preview)
