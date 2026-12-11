---
description: "Faça perguntas sobre recursos, configurações e fluxos de trabalho do Rayforge."
---

# Assistente

O assistente responde perguntas sobre o Rayforge usando a documentação e o comportamento do
aplicativo. Ele pode pesquisar as informações antes de responder.

![O assistente Ask Rayforge no painel inferior](/screenshots/addon-cloud-assistant.webp)

## Antes de começar

- Ative **Rayforge Cloud** em **Configurações - Addons**.
- A primeira pergunta emite automaticamente uma chave de API gratuita.
- Uma chave de licença na
  [página de configurações do Rayforge Cloud](../../application-settings/addons.md) aumenta o limite
  do servidor.

## Fazer uma pergunta

1. Abra **Ferramentas - Ask Rayforge...** ou selecione **Assistente** no painel inferior.
2. Digite sua pergunta e pressione Enter ou o botão de brilho.
3. Leia a resposta. Expanda **Pensando** para ver as etapas da pesquisa.
4. Use o botão de limpar no canto superior direito para iniciar uma nova conversa.
5. Enquanto uma resposta está sendo gerada, pressione **Esc** ou o botão de parar para cancelar.

O assistente conhece o Rayforge em si, não o conteúdo do seu documento ou seleção atual. Ele
responde a partir da documentação e do comportamento do aplicativo. Para responder com precisão, ele
também recebe sua versão do Rayforge, a configuração atual e as últimas 100 mensagens de log. Chaves
de API e de licença são removidas antes do envio.

## Limites

O nível gratuito é limitado. A rodapé da transcrição mostra o uso de hoje; uma chave de licença na
página de configurações do Rayforge Cloud aumenta o limite.
