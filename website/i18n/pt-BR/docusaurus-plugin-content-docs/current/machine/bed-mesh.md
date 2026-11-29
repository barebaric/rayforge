---
description:
  "Sondeie a superfície de trabalho do seu laser em uma grade e compense automaticamente uma mesa
  irregular. Mantém o ponto focal sobre o material em mesas grandes ou onduladas."
---

# Malha da mesa

Grandes superfícies de trabalho raramente são perfeitamente planas. Quando a altura da mesa varia
mais do que a profundidade de foco do seu laser, os cortes ficam inconsistentes ao longo do
material. O recurso de malha da mesa mede a altura da superfície em uma grade e compensa o eixo Z do
trajeto para que o ponto focal siga a superfície real.

![Malha da mesa](/screenshots/machine-settings-bed-mesh.webp)

## Requisitos

A malha da mesa requer uma máquina com eixo Z e um driver que suporte sonda (GRBL, Marlin, Smoothie
e OctoPrint atualmente). A página **Malha da mesa** só aparece em **Configurações → Máquina** quando
ambos estão presentes. Ela fica após a página do dispositivo.

## Medir a mesa

Abra **Configurações → Máquina** e navegue até a página **Malha da mesa**.

1. **Grade de medição**: Defina a área a ser medida (origem X/Y, largura, altura) e a densidade da
   grade (colunas e linhas). A página mostra o número de pontos de medição e estima a duração.
   Grades mais densas seguem a superfície com mais precisão, mas levam mais tempo.
2. **Medição**: Configure a velocidade de avanço da medição, o quanto a cabeça pode descer
   procurando a superfície em cada ponto (Curso máximo) e a altura Z segura usada para mover entre
   os pontos. A Z segura é uma posição, não uma distância; pode ser negativa em máquinas que
   referenciam Z para cima.
3. Clique em **Iniciar medição**. A máquina visita cada ponto da grade em padrão serpenteante e toca
   a superfície em cada um; a visualização 3D é preenchida ao vivo conforme os resultados chegam.
   Você pode interromper a execução a qualquer momento; a malha só é salva quando a grade completa
   termina.

A malha é armazenada junto com o perfil da máquina e exibida como uma superfície 3D colorida: as
áreas azuis são mais baixas e as vermelhas mais altas. Use o botão **Excluir malha** para removê- la
se não quiser mais compensação de altura.

:::note Durante a medição, a cabeça se move por toda a área da grade. Limpe a mesa de objetos que
possam bloquear a sonda e certifique-se de que a ponta da sonda (ou a mira do laser) alcance a
superfície em todos os pontos da grade. :::

## Aplicar a malha

Medir apenas registra o mapa de altura — aplicá-lo é controlado por trabalho:

- **Aplicar aos trabalhos por padrão**: Ative esta opção na página Malha da mesa para compensar o
  eixo Z de todos os trabalhos nesta máquina.
- **Substituição por fluxo de trabalho**: Nas configurações de um fluxo de trabalho (**Configurações
  do fluxo de trabalho…** → Pós-processamento), o padrão da máquina aparece com as ações
  **Personalizar** e **Desativar**. Personalizar copia a correção para o fluxo de trabalho, onde
  você pode ajustar o **deslocamento de foco** (a que distância acima da superfície medida o ponto
  de foco deve ficar); desativar desliga a correção apenas para esse fluxo de trabalho. Remover a
  entrada do fluxo de trabalho volta ao padrão da máquina.
- **Subdividir nas linhas da grade**: Ative esta opção para dividir cortes retos nas linhas da
  grade, de modo que Z siga a mesa entre os pontos de medição. Isso gera mais comandos,
  principalmente na gravação raster.

A correção se aplica tanto a movimentos de corte quanto de deslocamento, e os arcos continuam arcos
(tornam-se helicoidais). Ela roda no trajeto final em coordenadas da máquina e considera o
deslocamento Z do sistema de coordenadas de trabalho ativo, de modo que um trabalho em Z 0 segue a
altura da mesa mais o deslocamento de foco, em vez da Z de máquina medida bruta.

Se o postscript da sua máquina retorna à origem, adicione uma subida em Z antes desse movimento (por
exemplo `G0 Z0`, usando uma altura segura para a sua máquina) para que a cabeça não volte à origem
na altura do último corte.

---

## Páginas relacionadas## Páginas relacionadas

- [Configurações de hardware](hardware) - Dimensões da máquina e configuração dos eixos
- [Configurações do dispositivo](device) - Conexão e opções do controlador
- [Visualização 3D](../ui/3d-preview.md) - Visualização 3D do trajeto
