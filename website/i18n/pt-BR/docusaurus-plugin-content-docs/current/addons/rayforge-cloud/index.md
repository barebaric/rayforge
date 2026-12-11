---
description: "Conecte o Rayforge aos serviços hospedados do Rayforge Cloud."
---

# Rayforge Cloud

O Rayforge Cloud conecta o Rayforge a serviços hospedados. O addon é um conector genérico: cada
serviço é independente, e novos serviços aparecerão aqui à medida que estiverem disponíveis.

## Serviços

- [Mapa de profundidade](depthmap.md) - transforma uma foto em um mapa de altura em tons de cinza
  para gravação com potência variável.
- [Assistente](assistant.md) - responde perguntas sobre recursos, configurações e fluxos de trabalho
  do Rayforge.
- [Problemas](issues.md) - envia um relatório de problema e, opcionalmente, um pacote de depuração.
  Planejado.
- [Privacidade](privacy.md) - quais dados o Rayforge Cloud recebe e como são usados.

## Configuração

Ative **Rayforge Cloud** em **Configurações - Addons**. Não é preciso uma conta: a primeira
solicitação a um serviço configura automaticamente o Rayforge Cloud e emite uma chave de API
gratuita.

Uma chave de licença nas [configurações do Rayforge Cloud](../../application-settings/addons.md)
reivindica o nível pago e aumenta os limites do servidor. O servidor verifica a chave, e o Rayforge
a mantém apenas no arquivo de configurações do addon, legível somente pelo proprietário.

## Servidor

Por padrão, o addon usa o servidor Rayforge Cloud em `https://ai.barebaric.com`. Uma instância
auto-hospedada pode ser configurada com a variável de ambiente `RAYFORGE_CLOUD_URL` ou editando a
URL do servidor.
