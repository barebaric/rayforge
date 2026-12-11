---
description:
  "Transforme uma foto em um mapa de profundidade em tons de cinza para gravação com potência
  variável."
---

# Mapa de profundidade

O serviço Mapa de profundidade transforma uma fotografia em um mapa de altura em tons de cinza que
pode ser gravado com potência laser variável. As áreas claras e escuras do resultado controlam a
profundidade da gravação no material.

![A caixa de diálogo Gerar mapa de profundidade](/screenshots/addon-cloud-depthmap.webp)

## Antes de começar

- Ative **Rayforge Cloud** em **Configurações - Addons**.
- Importe a foto que deseja converter.
- Selecione exatamente uma peça na tela.

Não é preciso configurar uma chave de API separada: a primeira conversão emite uma chave gratuita
automaticamente.

## Converter uma foto

1. Selecione a peça de imagem na tela.
2. Abra **Ferramentas - Gerar mapa de profundidade...**
3. Ajuste as configurações de conversão à direita.
4. Clique em **Pré-visualizar** para executar a conversão e examinar o resultado.
5. Clique em **Adicionar ao documento** para manter o resultado.

Edições de imagem existentes, como Inverter ou Ajustar, são aplicadas à origem antes de ela ser
enviada ao serviço. A nova peça mantém o tamanho físico da origem e é colocada ao lado dela em uma
única etapa de desfazer.

## Configurações

- **Realçar relevo** destaca os detalhes da superfície. Desative para manter a faixa de profundidade
  do próprio modelo, que é mais plana, mas estritamente fiel.
- **Inverter** faz das áreas claras os cortes mais profundos.
- **Intensidade do realce** controla quanto relevo é elevado. Valores mais altos também elevam mais
  ruído.
- **Resolução** é o número de pixels com que o modelo trabalha. Valores mais altos mantêm mais
  detalhes e demoram mais.

## Limites e licença

A caixa de diálogo mostra quantas conversões restam hoje. O nível gratuito é limitado; uma chave de
licença nas [configurações do provedor Rayforge Cloud](../../application-settings/ai-provider.md)
reivindica o nível pago e aumenta o limite. Uma inicialização a frio pode demorar porque o servidor
carrega o modelo de profundidade no primeiro uso.
